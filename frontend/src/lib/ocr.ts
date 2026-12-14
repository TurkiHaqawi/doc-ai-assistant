import type { OcrMode } from './api'

export const OCR_HELP: Record<OcrMode, string> = {
  auto: 'Use the PDF text layer; OCR only images, scanned pages and broken text layers. Best for digital PDFs (exact numbers).',
  force: 'Full-page OCR on every page, ignoring the text layer. For scans or garbled text. Slow (~1–2 min/page on CPU).',
  off: 'No OCR. Fastest, but text inside images and scanned pages is lost.',
}
