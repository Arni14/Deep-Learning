import type { Metadata } from 'next';
import './globals.css';
import Nav from '@/components/Nav';

export const metadata: Metadata = {
  title: 'Wellness',
  description: 'A calm space to track your days and reflect on your progress.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen">
        <Nav />
        <main className="max-w-2xl mx-auto px-5 py-10">{children}</main>
      </body>
    </html>
  );
}
