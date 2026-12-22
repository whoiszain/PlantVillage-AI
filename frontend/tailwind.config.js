export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: { ink: "#06130D", forest: "#0B2A1B", leaf: "#12B76A", lime: "#B6F36B" },
      fontFamily: {
        display: ["Bricolage Grotesque", "DM Sans", "sans-serif"],
        sans: ["DM Sans", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
