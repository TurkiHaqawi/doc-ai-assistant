// One color per Docling label, used for both the page overlay boxes and the chips.
// Tailwind classes are written out in full so the compiler can see them.

type LabelStyle = { color: string; chip: string; name: string }

const STYLES: Record<string, LabelStyle> = {
  title: { color: '#4f46e5', chip: 'bg-indigo-100 text-indigo-800', name: 'Title' },
  section_header: { color: '#4f46e5', chip: 'bg-indigo-100 text-indigo-800', name: 'Heading' },
  text: { color: '#0284c7', chip: 'bg-sky-100 text-sky-800', name: 'Text' },
  paragraph: { color: '#0284c7', chip: 'bg-sky-100 text-sky-800', name: 'Paragraph' },
  list_item: { color: '#7c3aed', chip: 'bg-violet-100 text-violet-800', name: 'List item' },
  table: { color: '#059669', chip: 'bg-emerald-100 text-emerald-800', name: 'Table' },
  picture: { color: '#d97706', chip: 'bg-amber-100 text-amber-800', name: 'Picture' },
  chart: { color: '#d97706', chip: 'bg-amber-100 text-amber-800', name: 'Chart' },
  caption: { color: '#db2777', chip: 'bg-pink-100 text-pink-800', name: 'Caption' },
  key_value_region: { color: '#0d9488', chip: 'bg-teal-100 text-teal-800', name: 'Key-value' },
  form: { color: '#0d9488', chip: 'bg-teal-100 text-teal-800', name: 'Form' },
  code: { color: '#ea580c', chip: 'bg-orange-100 text-orange-800', name: 'Code' },
  formula: { color: '#ea580c', chip: 'bg-orange-100 text-orange-800', name: 'Formula' },
  page_header: { color: '#6b7280', chip: 'bg-gray-200 text-gray-700', name: 'Page header' },
  page_footer: { color: '#6b7280', chip: 'bg-gray-200 text-gray-700', name: 'Page footer' },
}

const FALLBACK: LabelStyle = { color: '#64748b', chip: 'bg-slate-100 text-slate-700', name: '' }

export function labelStyle(label: string): LabelStyle {
  return STYLES[label] ?? { ...FALLBACK, name: label.replaceAll('_', ' ') }
}

// Chunk types reuse the element palette so a "table" looks the same everywhere.
const CHUNK_STYLES: Record<string, LabelStyle> = {
  text: STYLES.text,
  table: STYLES.table,
  figure: STYLES.picture,
}

export function chunkTypeStyle(type: string): LabelStyle {
  return CHUNK_STYLES[type] ?? FALLBACK
}
