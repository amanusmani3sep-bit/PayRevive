import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PayRevive — AI-Powered Payment Failure Recovery",
  description:
    "Recover failed payments with explainable ML scoring and adaptive retry orchestration.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
