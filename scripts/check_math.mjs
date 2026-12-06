import fs from 'fs';
import path from 'path';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({
  packages: AllPackages.filter((p) => !['bussproofs'].includes(p)),
  formatError: (jax, err) => {
    throw err;
  },
});
const doc = mathjax.document('', {
  InputJax: tex,
  OutputJax: new SVG({ fontCache: 'none' }),
});

const files = process.argv.slice(2);
if (files.length === 0) {
  console.error('Usage: node check_math.mjs <file1.md> [file2.md ...]');
  process.exit(2);
}

let totalErrs = 0;
let totalPipes = 0;
let totalStrayDollars = 0;
let totalWide = [];
let totalMissingLinks = [];

for (const fileArg of files) {
  const absPath = path.resolve(fileArg);
  const baseDir = path.dirname(absPath);
  const md = fs.readFileSync(absPath, 'utf8');
  const lines = md.split('\n');
  const items = [];

  // 1. Extract ```math display blocks
  let inMath = false;
  let inCode = false;
  let buf = [];
  let start = 0;
  lines.forEach((l, i) => {
    const s = l.replace(/^>\s?/, '').replace(/^\s+/, '');
    if (!inMath && !inCode && s.startsWith('```math')) {
      inMath = true;
      buf = [];
      start = i + 1;
    } else if (inMath && s.startsWith('```')) {
      inMath = false;
      items.push({ display: true, tex: buf.join('\n'), line: start });
    } else if (inMath) {
      buf.push(s);
    } else if (!inCode && s.startsWith('```')) {
      inCode = true;
    } else if (inCode && s.startsWith('```')) {
      inCode = false;
    }
  });

  // 2. Extract $`...`$ inline formulas outside fenced blocks and check stray $$
  let inFence = false;
  lines.forEach((l, i) => {
    const s = l.replace(/^>\s?/, '').trim();
    if (s.startsWith('```')) {
      inFence = !inFence;
      return;
    }
    if (inFence) return;
    if (/(^|[^\\])\$\$/.test(l)) {
      totalStrayDollars++;
      console.log(`STRAY-$$ ${fileArg}:${i + 1}: ${l.trim().slice(0, 100)}`);
    }
    const strippedLine = l.replace(/\$`[^`]+`\$/g, '').replace(/`[^`]*`/g, '');
    if (strippedLine.includes('$') || /`\$`|\$``/.test(l)) {
      totalStrayDollars++;
      console.log(`BARE-$ ${fileArg}:${i + 1}: ${l.trim().slice(0, 100)}`);
    }
    for (const m of l.matchAll(/\$`([^`]+)`\$/g)) {
      items.push({ display: false, tex: m[1], line: i + 1, row: l });
    }
  });

  // 3. Validate formulas with MathJax + width + pipe-in-table check
  let fileWide = [];
  let fileErrs = 0;
  let filePipes = 0;
  for (const it of items) {
    try {
      const node = doc.convert(it.tex, { display: it.display });
      const svg = adaptor.outerHTML(node);
      const w = parseFloat((svg.match(/width="([\d.]+)ex"/) || [])[1] || 0);
      if (it.display && w > 95) {
        fileWide.push([fileArg, it.line, w]);
        totalWide.push([fileArg, it.line, w]);
      }
    } catch (e) {
      fileErrs++;
      totalErrs++;
      console.log(`ERROR ${fileArg}:${it.line}`, e.message, '\n   ', it.tex.slice(0, 120));
    }
    if (!it.display && it.row && it.row.trim().startsWith('|') && it.tex.includes('|')) {
      filePipes++;
      totalPipes++;
      console.log(`PIPE-IN-TABLE ${fileArg}:${it.line}`, it.tex);
    }
  }

  // 4. Validate relative markdown & HTML links/images (ignoring code blocks)
  inFence = false;
  lines.forEach((l, i) => {
    const s = l.replace(/^>\s?/, '').trim();
    if (s.startsWith('```')) {
      inFence = !inFence;
      return;
    }
    if (inFence) return;

    const cleanLine = l.replace(/`[^`]*`/g, '');
    for (const m of cleanLine.matchAll(/\]\(((?!https?:|mailto:|#)[^)\s]+)\)/g)) {
      const target = m[1].split('#')[0];
      if (target && !fs.existsSync(path.resolve(baseDir, target))) {
        totalMissingLinks.push(`${fileArg}:${i + 1} -> ${m[1]}`);
      }
    }
    for (const m of cleanLine.matchAll(/(?:src|href)="((?!https?:|mailto:|#)[^"\s]+)"/g)) {
      const target = m[1].split('#')[0];
      if (target && !fs.existsSync(path.resolve(baseDir, target))) {
        totalMissingLinks.push(`${fileArg}:${i + 1} -> ${m[1]}`);
      }
    }
  });

  const dispCount = items.filter((i) => i.display).length;
  console.log(
    `${fileArg}: checked ${items.length} formulas (${dispCount} display), errors=${fileErrs}, pipes=${filePipes}, wide(>95ex)=${JSON.stringify(fileWide)}`
  );
}

if (totalMissingLinks.length) {
  console.log('MISSING-LINKS:', JSON.stringify(totalMissingLinks, null, 2));
}

if (totalErrs || totalPipes || totalStrayDollars || totalWide.length || totalMissingLinks.length) {
  console.log('FAIL');
  process.exit(1);
}
console.log('OK');
