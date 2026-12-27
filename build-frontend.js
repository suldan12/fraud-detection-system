// Vercel build: the static page plus a config.js pointing at the backend.
const fs = require('fs');

const url = (process.env.API_URL || '').replace(/\/+$/, '');
if (!/^https:\/\/[^/]+$/.test(url)) {
  console.error('Set API_URL to the backend address, for example https://name.up.railway.app');
  process.exit(1);
}
fs.mkdirSync('dist', { recursive: true });
fs.copyFileSync('static/index.html', 'dist/index.html');
fs.writeFileSync('dist/config.js', `window.APP_CONFIG = ${JSON.stringify({ API_URL: url })};\n`);
