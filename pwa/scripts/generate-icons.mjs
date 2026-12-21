// Generates minimal crisp 192x192 and 512x512 PNG icons using only Node built-ins (zlib).
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateSync } from 'node:zlib';

const __dirname = dirname(fileURLToPath(import.meta.url));
const outDir = resolve(__dirname, '..', 'public', 'icons');
mkdirSync(outDir, { recursive: true });

function crc32(buf) {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc ^= buf[i];
    for (let j = 0; j < 8; j++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function renderIcon(size) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  const cx = size / 2;
  const cy = size / 2;
  const outerR = size * 0.42;
  const ringR = size * 0.28;
  const ringW = size * 0.055;
  const pupilR = size * 0.11;
  const cornerR = size * 0.2;

  for (let y = 0; y < size; y++) {
    const rowStart = y * (size * 4 + 1);
    raw[rowStart] = 0; // filter: None
    for (let x = 0; x < size; x++) {
      const px = rowStart + 1 + x * 4;
      // Rounded square mask
      const rx = Math.max(0, Math.abs(x - cx + 0.5) - (size / 2 - cornerR));
      const ry = Math.max(0, Math.abs(y - cy + 0.5) - (size / 2 - cornerR));
      const cornerDist = Math.hypot(rx, ry);
      if (cornerDist > cornerR) {
        raw[px] = 0;
        raw[px + 1] = 0;
        raw[px + 2] = 0;
        raw[px + 3] = 0;
        continue;
      }

      // Background gradient (deep clinical teal #0f766e -> #0f172a)
      const t = (x + y) / (2 * size);
      let r = Math.round(13 * (1 - t) + 15 * t);
      let g = Math.round(148 * (1 - t) + 118 * t);
      let b = Math.round(136 * (1 - t) + 110 * t);

      const d = Math.hypot(x - cx + 0.5, y - cy + 0.5);
      // Soft outer halo circle (retinal FOV symbol)
      if (d < outerR && d > outerR - size * 0.03) {
        r = 204;
        g = 251;
        b = 241;
      } else if (Math.abs(d - ringR) < ringW) {
        // Inner white iris/lens ring
        r = 255;
        g = 255;
        b = 255;
      } else if (d < pupilR) {
        // Deep slate pupil
        r = 15;
        g = 23;
        b = 42;
      } else if (Math.hypot(x - (cx + size * 0.035), y - (cy - size * 0.035)) < size * 0.035) {
        // Catchlight highlight
        r = 240;
        g = 253;
        b = 250;
      }

      // Subtle medical crosshair ticks
      const onH = Math.abs(y - cy + 0.5) < size * 0.012 && Math.abs(x - cx + 0.5) > ringR + ringW && Math.abs(x - cx + 0.5) < outerR - size * 0.04;
      const onV = Math.abs(x - cx + 0.5) < size * 0.012 && Math.abs(y - cy + 0.5) > ringR + ringW && Math.abs(y - cy + 0.5) < outerR - size * 0.04;
      if (onH || onV) {
        r = 153;
        g = 246;
        b = 228;
      }

      raw[px] = r;
      raw[px + 1] = g;
      raw[px + 2] = b;
      raw[px + 3] = 255;
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  return Buffer.concat([
    signature,
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

for (const size of [192, 512]) {
  writeFileSync(join(outDir, `icon-${size}.png`), renderIcon(size));
}
console.log('[generate-icons] Wrote icon-192.png and icon-512.png');
