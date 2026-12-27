// Vercel build: the static page plus a config.js pointing at the backend.
const fs = require('fs');

const url = (process.env.API_URL || '').replace(/\/+$/, '');
// Preview builds may run without a backend: the page then says the API URL
// is not configured. Production builds must have one.
const optional = !url && process.env.VERCEL_ENV === 'preview';
if (!optional && !/^https:\/\/[^/]+$/.test(url)) {
  console.error('Set API_URL to the backend address, for example https://name.up.railway.app');
  process.exit(1);
}
if (optional) console.warn('API_URL is not set: this preview cannot reach a backend');
fs.mkdirSync('dist', { recursive: true });
fs.copyFileSync('static/index.html', 'dist/index.html');
fs.writeFileSync('dist/config.js', `window.APP_CONFIG = ${JSON.stringify({ API_URL: url })};\n`);
