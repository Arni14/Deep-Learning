import type { Config } from 'tailwindcss';

const config: Config = {
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        sage: {
          50:  '#EFF4ED',
          100: '#D6E5D1',
          200: '#AFC9A8',
          300: '#83A87A',
          400: '#5F8857',
          500: '#4A6741',
          600: '#375030',
          700: '#273A22',
        },
        terra: {
          50:  '#FAF0E8',
          100: '#F3D8C5',
          200: '#E8B898',
          300: '#D99470',
          400: '#C9744D',
          500: '#B55A33',
          600: '#8F4427',
        },
        warm: {
          50:  '#FAF8F4',
          100: '#F3EFE7',
          200: '#E8E0D2',
          300: '#D5C9B5',
          400: '#B8A88F',
          500: '#9B8B72',
          600: '#7A6B56',
        },
      },
      fontFamily: {
        serif: ['Georgia', 'Cambria', '"Times New Roman"', 'serif'],
        sans:  ['system-ui', 'ui-sans-serif', 'sans-serif'],
      },
    },
  },
  plugins: [],
};

export default config;
