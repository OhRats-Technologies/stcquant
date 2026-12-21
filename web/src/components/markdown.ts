import { esc } from "./ui";

function resolveUrl(url: string, repoId: string, isImage: boolean): string {
  const u = url.trim();
  if (!u) return "";
  if (/^https?:\/\//i.test(u)) return u;
  if (u.startsWith("#")) return u;
  if (!repoId) return u;
  const clean = u.replace(/^\.\//, "").replace(/^\//, "");
  const mode = isImage ? "resolve" : "blob";
  return `https://huggingface.co/${repoId}/${mode}/main/${clean}`;
}

function renderInline(raw: string, repoId: string): string {
  const tokens: string[] = [];
  const stash = (html: string): string => {
    const idx = tokens.length;
    tokens.push(html);
    return `\u0000${idx}\u0000`;
  };

  let s = raw;

  // 1. Inline code
  s = s.replace(/`([^`]+)`/g, (_, code: string) => stash(`<code>${esc(code)}</code>`));

  // 2. Linked badge images: [![alt](img)](href)
  s = s.replace(
    /\[!\[([^\]]*)\]\(([^)]+)\)\]\(([^)]+)\)/g,
    (_, alt: string, img: string, href: string) => {
      const src = resolveUrl(img, repoId, true);
      const link = resolveUrl(href, repoId, false);
      return stash(
        `<a class="md-badge-link" href="${esc(link)}" target="_blank" rel="noopener noreferrer"><img class="md-badge-img" src="${esc(src)}" alt="${esc(alt)}" loading="lazy" /></a>`
      );
    }
  );

  // 3. Images: ![alt](img)
  s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt: string, img: string) => {
    const src = resolveUrl(img, repoId, true);
    return stash(`<img class="md-img" src="${esc(src)}" alt="${esc(alt)}" loading="lazy" />`);
  });

  // 4. Links: [text](href)
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, text: string, href: string) => {
    const link = resolveUrl(href, repoId, false);
    return stash(
      `<a href="${esc(link)}" target="_blank" rel="noopener noreferrer">${esc(text)}</a>`
    );
  });

  // Escape remaining plain text
  s = esc(s);

  // 5. Bold+italic, bold, italic
  s = s.replace(/\*\*\*([^*]+)\*\*\*/g, "<strong><em>$1</em></strong>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");

  // Restore stashed HTML tokens
  return s.replace(/\u0000(\d+)\u0000/g, (_, i: string) => tokens[Number(i)] || "");
}

function isTableSep(line: string): boolean {
  return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);
}

function splitTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((c) => c.trim());
}

export function renderMarkdown(md: string, repoId = ""): string {
  // Strip raw HTML wrapper tags commonly used in HF READMEs (<div align="center">, </p>, <br>, etc.)
  const cleaned = md
    .replace(/<div[^>]*>/gi, "\n")
    .replace(/<\/div>/gi, "\n")
    .replace(/<p[^>]*>/gi, "\n")
    .replace(/<\/p>/gi, "\n")
    .replace(/<br\s*\/?>/gi, "\n");

  const lines = cleaned.split(/\r?\n/);
  const out: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      out.push(
        `<pre class="md-pre"${lang ? ` data-lang="${esc(lang)}"` : ""}><code>${esc(codeLines.join("\n"))}</code></pre>`
      );
      continue;
    }

    // Horizontal rule
    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      out.push('<hr class="md-hr" />');
      i++;
      continue;
    }

    // Headings
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const level = hMatch[1].length;
      out.push(`<h${level} class="md-h${level}">${renderInline(hMatch[2], repoId)}</h${level}>`);
      i++;
      continue;
    }

    // Markdown table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const headers = splitTableRow(lines[i]);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h, repoId)}</th>`).join("")}</tr></thead>`;
      const tbody = `<tbody>${rows
        .map((r) => `<tr>${r.map((c) => `<td>${renderInline(c, repoId)}</td>`).join("")}</tr>`)
        .join("")}</tbody>`;
      out.push(`<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`);
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const qLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        qLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      out.push(`<blockquote class="md-quote">${renderInline(qLines.join(" "), repoId)}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^[-*+]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInline(lines[i].trim().replace(/^[-*+]\s+/, ""), repoId)}</li>`);
        i++;
      }
      out.push(`<ul class="md-list">${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""), repoId)}</li>`);
        i++;
      }
      out.push(`<ol class="md-list">${items.join("")}</ol>`);
      continue;
    }

    // Badge row (consecutive badge links)
    if (/^\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)$/.test(trimmed)) {
      const badges: string[] = [];
      while (i < lines.length && /^\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)$/.test(lines[i].trim())) {
        badges.push(renderInline(lines[i].trim(), repoId));
        i++;
      }
      out.push(`<div class="md-badges">${badges.join("")}</div>`);
      continue;
    }

    // Paragraph
    const pLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trim().startsWith("#") &&
      !lines[i].trim().startsWith("```") &&
      !lines[i].trim().startsWith(">") &&
      !/^[-*+]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !/^([-*_])\1{2,}$/.test(lines[i].trim())
    ) {
      if (lines[i].trim().includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) break;
      pLines.push(lines[i].trim());
      i++;
    }
    if (pLines.length > 0) {
      out.push(`<p class="md-p">${renderInline(pLines.join(" "), repoId)}</p>`);
    }
  }

  return `<div class="md-body">${out.join("")}</div>`;
}
