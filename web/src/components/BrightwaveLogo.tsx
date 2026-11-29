"use client";

import React from "react";

interface BrightwaveLogoProps {
  size?: "sm" | "md" | "lg";
  className?: string;
}

const SIZE_MAP = {
  sm: "h-7 w-7",
  md: "h-9 w-9",
  lg: "h-11 w-11",
};

export function BrightwaveLogo({ size = "md", className = "" }: BrightwaveLogoProps) {
  const id = React.useId().replace(/:/g, "");
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={`${SIZE_MAP[size]} shrink-0 drop-shadow-sm ${className}`}
    >
      <defs>
        <linearGradient id={`bw-bg-${id}`} x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0F766E" />
          <stop offset="100%" stopColor="#14B8A6" />
        </linearGradient>
        <linearGradient id={`bw-spark-${id}`} x1="40" y1="12" x2="52" y2="24" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FEF3C7" />
          <stop offset="100%" stopColor="#FFFFFF" />
        </linearGradient>
      </defs>
      <rect x="4" y="4" width="56" height="56" rx="16" fill={`url(#bw-bg-${id})`} />
      <rect x="5" y="5" width="54" height="54" rx="15" stroke="white" strokeOpacity="0.18" strokeWidth="2" />
      <path
        d="M14 37.5C19 37.5 21 25 26 25C31 25 32.5 41 37.5 41C42 41 44.5 29.5 50 29.5"
        stroke="white"
        strokeWidth="4.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M14 45.5C20 45.5 23 39.5 28 39.5C33 39.5 35.5 47.5 41.5 47.5C45.5 47.5 47.5 43.5 50 42.5"
        stroke="white"
        strokeOpacity="0.48"
        strokeWidth="3"
        strokeLinecap="round"
      />
      <path
        d="M46 11.5L47.6 15.9L52 17.5L47.6 19.1L46 23.5L44.4 19.1L40 17.5L44.4 15.9L46 11.5Z"
        fill={`url(#bw-spark-${id})`}
      />
    </svg>
  );
}
