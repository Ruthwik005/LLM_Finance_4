const c = (v) => `rgb(var(--${v}) / <alpha-value>)`
/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  darkMode: ['class', '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: {
        bg: c('bg'), surface: c('surface'), surface2: c('surface2'), line: c('line'),
        fg: c('fg'), muted: c('muted'), faint: c('faint'),
        buy: c('buy'), sell: c('sell'), pos: c('pos'), neg: c('neg'), warn: c('warn'),
        brand: c('brand'), brand2: c('brand2'), accent: c('accent'),
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"SF Mono"', 'ui-monospace', 'Menlo', 'monospace'],
      },
      fontSize: { '2xs': ['11px', '14px'] },
      boxShadow: {
        glow: '0 0 0 1px rgb(var(--brand) / .35), 0 8px 40px -8px rgb(var(--brand) / .45)',
        card: '0 1px 0 rgb(255 255 255 / .03) inset, 0 12px 32px -16px rgb(0 0 0 / .5)',
      },
      keyframes: {
        marquee: { from: { transform: 'translateX(0)' }, to: { transform: 'translateX(-50%)' } },
        shimmer: { from: { backgroundPosition: '200% 0' }, to: { backgroundPosition: '-200% 0' } },
        pulseDot: { '0%,100%': { opacity: 1 }, '50%': { opacity: .35 } },
        floaty: { '0%,100%': { transform: 'translateY(0)' }, '50%': { transform: 'translateY(-8px)' } },
      },
      animation: {
        marquee: 'marquee 40s linear infinite', shimmer: 'shimmer 1.6s linear infinite',
        pulseDot: 'pulseDot 1.6s ease-in-out infinite', floaty: 'floaty 7s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
