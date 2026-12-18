interface EndozoLogoProps {
  size?: number;
}

export function EndozoLogo({ size = 24 }: EndozoLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect x="2" y="2" width="20" height="20" rx="5" stroke="currentColor" strokeWidth="1.8" />
      <circle cx="12" cy="12" r="4.5" stroke="currentColor" strokeWidth="1.8" />
      <line x1="12" y1="4.5" x2="12" y2="7.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <line x1="12" y1="16.5" x2="12" y2="19.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <line x1="4.5" y1="12" x2="7.5" y2="12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <line x1="16.5" y1="12" x2="19.5" y2="12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}
