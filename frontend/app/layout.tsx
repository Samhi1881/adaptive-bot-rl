import "./globals.css";
import type { Metadata } from "next";
import Nav from "@/components/Nav";

export const metadata: Metadata = { title: "Adaptive Bot-Traffic RL", description: "Research dashboard for RL-based bot-traffic mitigation" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en"><body><div className="flex"><Nav /><main className="flex-1 p-5 lg:p-7 max-w-[1600px] min-w-0 mx-auto">{children}</main></div></body></html>
  );
}
