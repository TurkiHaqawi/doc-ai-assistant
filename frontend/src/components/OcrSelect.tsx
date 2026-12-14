import type { OcrMode } from '../lib/api'
import { OCR_HELP } from '../lib/ocr'
import { Select } from './ui'

export function OcrSelect({
  value,
  onChange,
  disabled,
}: {
  value: OcrMode
  onChange: (m: OcrMode) => void
  disabled?: boolean
}) {
  return (
    <Select
      value={value}
      disabled={disabled}
      title={OCR_HELP[value]}
      aria-label="Text recognition (OCR) mode"
      onChange={(e) => onChange(e.target.value as OcrMode)}
    >
      <option value="auto">OCR: automatic</option>
      <option value="force">OCR: every page</option>
      <option value="off">OCR: off</option>
    </Select>
  )
}
