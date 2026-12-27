import { defineConfig } from "vite";
const server = {
  host: "127.0.0.1",
  port: 5174,
  strictPort: true,
  proxy: { "/api": { target: "http://127.0.0.1:8001", changeOrigin: true } },
};
export default defineConfig({ server, preview: server, build:{rollupOptions:{output:{manualChunks:{markdown:["react-markdown","remark-gfm","rehype-highlight"]}}}} });
