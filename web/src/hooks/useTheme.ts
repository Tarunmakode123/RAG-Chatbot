"use client";

import { useEffect, useState } from "react";

const THEME_STORAGE_KEY = "brightwave_theme";

export function useTheme(): [boolean, () => void] {
  const [darkMode, setDarkMode] = useState(true);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      // Dark is the default; an explicit saved preference always wins.
      const isDark = saved !== "light";
      setDarkMode(isDark);
      document.documentElement.classList.toggle("dark", isDark);
    } catch {
      // Ignore storage failures
    }
  }, []);

  function toggleTheme() {
    setDarkMode((prev) => {
      const next = !prev;
      document.documentElement.classList.toggle("dark", next);
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, next ? "dark" : "light");
      } catch {
        // Ignore storage failures
      }
      return next;
    });
  }

  return [darkMode, toggleTheme];
}
