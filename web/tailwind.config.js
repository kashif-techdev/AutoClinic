/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#1d332e",
        moss: "#dce9df",
        leaf: "#3d735e",
        paper: "#f5f7f3",
        clay: "#b65e4d",
      },
      boxShadow: {
        card: "0 18px 55px rgba(29, 51, 46, 0.08)",
      },
    },
  },
  plugins: [],
};
