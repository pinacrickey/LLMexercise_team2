import type { Metadata } from 'next';
import './style.css';
export const metadata: Metadata = { title: 'Prompt Trim | 入力トークン削減', description: '日本語プロンプトを品質評価しながら圧縮' };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="ja"><body>{children}</body></html>; }
