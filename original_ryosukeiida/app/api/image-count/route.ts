import { NextResponse } from 'next/server';

export const runtime = 'nodejs';

type CountResult = { tokens: number; countingCostUsd: number; method: 'input_tokens' | 'chat_completion' };

async function countImage(dataUrl: string, prompt: string, model: string, base: string, key: string): Promise<CountResult> {
  const root = base.replace(/\/$/, '');
  const headers = { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` };
  const content: Array<Record<string, unknown>> = [];
  if (prompt.trim()) content.push({ type: 'input_text', text: prompt });
  content.push({ type: 'input_image', image_url: dataUrl, detail: 'auto' });

  const response = await fetch(`${root}/responses/input_tokens`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ model, input: [{ role: 'user', content }] }),
  });
  const data = await response.json().catch(() => ({}));
  if (response.ok && typeof data.input_tokens === 'number') {
    return { tokens: data.input_tokens, countingCostUsd: 0, method: 'input_tokens' };
  }

  const chatContent: Array<Record<string, unknown>> = [];
  if (prompt.trim()) chatContent.push({ type: 'text', text: prompt });
  chatContent.push({ type: 'image_url', image_url: { url: dataUrl, detail: 'auto' } });
  const chatResponse = await fetch(`${root}/chat/completions`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ model, messages: [{ role: 'user', content: chatContent }], max_completion_tokens: 8 }),
  });
  const chatData = await chatResponse.json().catch(() => ({}));
  const usage = chatData.usage;
  if (!chatResponse.ok || typeof usage?.prompt_tokens !== 'number') {
    throw new Error(chatData.error?.message || data.error?.message || `画像token計測に失敗しました (Responses ${response.status}, Chat ${chatResponse.status})`);
  }
  const inputRate = Number(process.env[model === 'gpt-6.1-sol' ? 'GPT6_1_SOL_INPUT_USD_PER_MILLION' : 'GPT6_LUNA_INPUT_USD_PER_MILLION'] || (model === 'gpt-6.1-sol' ? 2 : 0.1));
  const outputRate = Number(process.env[model === 'gpt-6.1-sol' ? 'GPT6_1_SOL_OUTPUT_USD_PER_MILLION' : 'GPT6_LUNA_OUTPUT_USD_PER_MILLION'] || (model === 'gpt-6.1-sol' ? 10 : 0.5));
  const countingCostUsd = Number(usage.prompt_tokens) * inputRate / 1_000_000 + Number(usage.completion_tokens || 0) * outputRate / 1_000_000;
  return { tokens: usage.prompt_tokens, countingCostUsd, method: 'chat_completion' };
}

export async function POST(request: Request) {
  try {
    const { prompt, model, images } = await request.json();
    if (!Array.isArray(images) || images.length < 2 || images.length > 5) {
      return NextResponse.json({ error: '元画像と圧縮候補を送ってください（最大5枚）' }, { status: 400 });
    }
    const allowedModels = ['gpt-6-luna', 'gpt-6.1-sol'];
    const targetModel = allowedModels.includes(model) ? model : 'gpt-6-luna';
    const key = targetModel === 'gpt-6.1-sol' ? process.env.TARGET_OPENAI_API_KEY_SOL : process.env.TARGET_OPENAI_API_KEY_LUNA;
    if (!key) return NextResponse.json({ error: `${targetModel === 'gpt-6.1-sol' ? 'TARGET_OPENAI_API_KEY_SOL' : 'TARGET_OPENAI_API_KEY_LUNA'}を.env.localに設定してください。` }, { status: 500 });
    const base = (process.env.TARGET_OPENAI_BASE_URL || 'https://api.openai.com/v1').trim();
    const results = await Promise.all(images.map(async (image: { name?: string; dataUrl?: string; width?: number; height?: number }) => {
      if (typeof image.dataUrl !== 'string' || !/^data:image\/(png|jpeg|webp);base64,/.test(image.dataUrl)) {
        throw new Error('PNG・JPEG・WebP画像を指定してください');
      }
      const counted = await countImage(image.dataUrl, typeof prompt === 'string' ? prompt : '', targetModel, base, key);
      return { name: String(image.name || '画像'), width: Number(image.width || 0), height: Number(image.height || 0), ...counted };
    }));
    const method = results.some((result) => result.method === 'chat_completion') ? 'chat_completion' : 'input_tokens';
    const inputRateUsdPerMillion = Number(process.env[targetModel === 'gpt-6.1-sol' ? 'GPT6_1_SOL_INPUT_USD_PER_MILLION' : 'GPT6_LUNA_INPUT_USD_PER_MILLION'] || (targetModel === 'gpt-6.1-sol' ? 2 : 0.1));
    return NextResponse.json({ targetModel, inputRateUsdPerMillion, results, countMethod: method, countingCostUsd: results.reduce((sum, result) => sum + result.countingCostUsd, 0) });
  } catch (error) {
    return NextResponse.json({ error: `画像計測に失敗しました: ${error instanceof Error ? error.message : '予期しないエラー'}` }, { status: 500 });
  }
}
