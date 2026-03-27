'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';

const links = [
  { href: '/',          label: 'Home'     },
  { href: '/log',       label: 'Log'      },
  { href: '/goals',     label: 'Goals'    },
  { href: '/insights',  label: 'Insights' },
];

export default function Nav() {
  const path = usePathname();

  return (
    <nav className="sticky top-0 z-10 bg-warm-50/90 backdrop-blur border-b border-warm-200">
      <div className="max-w-2xl mx-auto px-5 flex items-center gap-1 h-14">
        <span className="font-serif text-lg text-sage-600 mr-4">well</span>
        {links.map(({ href, label }) => {
          const active = path === href;
          return (
            <Link
              key={href}
              href={href}
              className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                active
                  ? 'bg-sage-100 text-sage-700'
                  : 'text-stone-500 hover:text-stone-700 hover:bg-warm-100'
              }`}
            >
              {label}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
