import type { Metadata } from 'next';
import './globals.css';
export const metadata: Metadata = { title: 'DevPilot — Your AI engineering workspace', description: 'Understand, debug, and improve your codebase with AI.' };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body>{children}</body></html>; }
