/** TumorGuard mark: a shield outline enclosing a stylised hemisphere contour. Original artwork. */
export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg className="lp-logo" width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden focusable="false">
      <defs>
        <linearGradient id="lp-logo-g" x1="4" y1="3" x2="28" y2="29" gradientUnits="userSpaceOnUse">
          <stop stopColor="#7ef0e4" /><stop offset="1" stopColor="#3f8cff" />
        </linearGradient>
      </defs>
      <path d="M16 2.5 27 6.6v8.2c0 7.1-4.6 12.3-11 14.7C9.6 27.1 5 21.9 5 14.8V6.6L16 2.5Z" stroke="url(#lp-logo-g)" strokeWidth="1.8" strokeLinejoin="round" />
      <path d="M10.2 16.4c-.9-3.3 1.4-6.4 4.6-6.6 1-.9 2.9-1 4 .1 2.4.1 3.9 2.3 3.3 4.6.8 1.6.1 3.6-1.6 4.1-.7 1.4-2.6 1.9-3.9 1-1.4.8-3.3.4-4-.9-1.6-.1-2.8-1.2-2.4-2.3Z" stroke="url(#lp-logo-g)" strokeWidth="1.5" strokeLinejoin="round" />
      <path d="M16 10.2v10.6M13 13.6c1.1.3 1.9 1.1 2.2 2.2M19.2 12.8c-1 .5-1.6 1.4-1.7 2.5" stroke="url(#lp-logo-g)" strokeWidth="1.2" strokeLinecap="round" />
    </svg>
  );
}
