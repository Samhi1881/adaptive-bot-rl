import type { Config } from "tailwindcss";
export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: { extend: { colors: {
    bg: "#121212", surface: "#191919", raised: "#222222", line: "#2e2e2e", ink: "#efefef", mute: "#9c9c9c",
    s1: "#338ced", s2: "#e76624", s3: "#00a888", s4: "#d28e05", s5: "#e24d8b",
    good: "#00a888", bad: "#e24d8b", warn: "#d28e05" } } },
  plugins: [],
} satisfies Config;
