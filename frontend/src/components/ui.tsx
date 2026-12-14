// Small shared building blocks. Every page uses these, so the app looks like one product.
import { AlertTriangle, CheckCircle2, CircleSlash, Info, Loader2, XCircle } from 'lucide-react'
import {
  type ButtonHTMLAttributes,
  type ComponentType,
  type ReactNode,
  type SelectHTMLAttributes,
  useEffect,
  useRef,
} from 'react'

import { cx } from '../lib/cx'

// ------------------------------------------------------------------ buttons
type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'
const VARIANTS: Record<Variant, string> = {
  primary: 'bg-brand text-on-brand hover:bg-brand-hover shadow-sm',
  secondary: 'bg-surface text-ink border border-line-strong hover:bg-subtle',
  ghost: 'text-ink-2 hover:bg-subtle hover:text-ink',
  danger: 'text-bad hover:bg-bad-bg',
}

export function Button({
  variant = 'secondary',
  size = 'md',
  icon: Icon,
  loading,
  className,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: Variant
  size?: 'sm' | 'md' | 'lg'
  icon?: ComponentType<{ className?: string }>
  loading?: boolean
}) {
  const sizes = { sm: 'h-8 px-2.5 text-[13px] gap-1.5', md: 'h-9 px-3.5 text-sm gap-2', lg: 'h-12 px-5 text-[15px] gap-2' }
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        'inline-flex shrink-0 items-center justify-center rounded-lg font-medium whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-45',
        sizes[size],
        VARIANTS[variant],
        className,
      )}
    >
      {loading ? <Loader2 className="size-4 animate-spin" /> : Icon ? <Icon className="size-4" /> : null}
      {children}
    </button>
  )
}

// ------------------------------------------------------------------ form controls
export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      {...rest}
      className={cx(
        'h-9 rounded-lg border border-line-strong bg-surface px-2.5 pr-8 text-sm text-ink shadow-xs disabled:opacity-45',
        className,
      )}
    >
      {children}
    </select>
  )
}

/** On/off switch with its label. `checked` = on. */
export function Switch({
  checked,
  onChange,
  label,
  disabled,
  title,
}: {
  checked: boolean
  onChange: (v: boolean) => void
  label?: ReactNode
  disabled?: boolean
  title?: string
}) {
  return (
    <label
      title={title}
      className={cx('inline-flex items-center gap-2 text-sm select-none', disabled ? 'opacity-45' : 'cursor-pointer')}
    >
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={cx(
          'relative h-5 w-9 shrink-0 rounded-full transition-colors',
          checked ? 'bg-brand' : 'bg-line-strong',
        )}
      >
        <span
          className={cx(
            'absolute top-0.5 left-0 size-4 rounded-full bg-white shadow transition-transform',
            checked ? 'translate-x-[18px]' : 'translate-x-0.5',
          )}
        />
      </button>
      {label}
    </label>
  )
}

/** A row of mutually exclusive options. */
export function Segmented<T extends string>({
  value,
  options,
  onChange,
  size = 'md',
}: {
  value: T
  options: { value: T; label: ReactNode; title?: string; disabled?: boolean }[]
  onChange: (v: T) => void
  size?: 'sm' | 'md'
}) {
  return (
    <div role="radiogroup" className="inline-flex rounded-lg border border-line bg-subtle p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          title={o.title}
          disabled={o.disabled}
          onClick={() => onChange(o.value)}
          className={cx(
            'inline-flex items-center gap-1.5 rounded-md font-medium whitespace-nowrap transition-colors disabled:opacity-40',
            size === 'sm' ? 'h-7 px-2.5 text-[13px]' : 'h-8 px-3 text-sm',
            value === o.value ? 'bg-surface text-ink shadow-sm' : 'text-ink-2 hover:text-ink',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

// ------------------------------------------------------------------ layout
export function PageHeader({
  title,
  description,
  actions,
  eyebrow,
}: {
  title: ReactNode
  description?: ReactNode
  actions?: ReactNode
  eyebrow?: ReactNode
}) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
      <div className="max-w-3xl">
        {eyebrow && <div className="mb-2 text-sm text-ink-3">{eyebrow}</div>}
        <h1 className="font-display text-[30px] leading-[1.1] font-bold tracking-[-0.02em] text-ink sm:text-[34px]">
          {title}
        </h1>
        {description && <p className="mt-2 text-[15px] text-ink-2">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  )
}

export function Panel({ className, children }: { className?: string; children: ReactNode }) {
  return <section className={cx('rounded-xl border border-line bg-surface', className)}>{children}</section>
}

export function SectionTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex items-baseline justify-between gap-3">
      <h2 className="font-display text-[17px] font-semibold tracking-[-0.01em] text-ink">{children}</h2>
      {aside && <div className="text-[13px] text-ink-3">{aside}</div>}
    </div>
  )
}

/** Key figures in a ruled row: big numbers, small labels. */
export function Figures({ items }: { items: { label: string; value: ReactNode; hint?: string }[] }) {
  return (
    // Each cell draws its left/top rule and is shifted 1px over it; overflow clips the
    // rules on the outer edge, so the grid can wrap at any width without stray lines.
    <dl className="grid grid-cols-[repeat(auto-fit,minmax(132px,1fr))] overflow-hidden border-y border-line">
      {items.map((it) => (
        <div key={it.label} title={it.hint} className="-mt-px -ml-px border-t border-l border-line px-4 py-3">
          <dt className="text-[13px] text-ink-3">{it.label}</dt>
          <dd className="font-display text-2xl font-semibold tracking-tight text-ink tabular-nums">{it.value}</dd>
        </div>
      ))}
    </dl>
  )
}

// ------------------------------------------------------------------ status
export type Tone = 'ok' | 'warn' | 'bad' | 'info' | 'neutral' | 'brand'
const TONES: Record<Tone, string> = {
  ok: 'bg-ok-bg text-ok',
  warn: 'bg-warn-bg text-warn',
  bad: 'bg-bad-bg text-bad',
  info: 'bg-info-bg text-info',
  neutral: 'bg-subtle text-ink-2',
  brand: 'bg-hl text-hl-ink',
}
const TONE_ICON: Record<Tone, ComponentType<{ className?: string }> | null> = {
  ok: CheckCircle2,
  warn: AlertTriangle,
  bad: XCircle,
  info: Info,
  neutral: CircleSlash,
  brand: null,
}

export function Pill({
  tone = 'neutral',
  icon,
  children,
  title,
  className,
}: {
  tone?: Tone
  icon?: ComponentType<{ className?: string }> | false
  children: ReactNode
  title?: string
  className?: string
}) {
  const Icon = icon === false ? null : (icon ?? TONE_ICON[tone])
  return (
    <span
      title={title}
      className={cx(
        'inline-flex h-6 items-center gap-1.5 rounded-full px-2.5 text-[13px] font-medium whitespace-nowrap',
        TONES[tone],
        className,
      )}
    >
      {Icon && <Icon className="size-3.5 shrink-0" />}
      {children}
    </span>
  )
}

export function Dot({ on, className }: { on: boolean | null; className?: string }) {
  return (
    <span
      aria-hidden
      className={cx(
        'inline-block size-2 shrink-0 rounded-full',
        on === null ? 'bg-ink-3/50' : on ? 'bg-[#3ccf91]' : 'bg-coral',
        className,
      )}
    />
  )
}

export function Callout({ tone = 'info', children, className }: { tone?: Tone; children: ReactNode; className?: string }) {
  const Icon = TONE_ICON[tone] ?? Info
  return (
    <div className={cx('flex gap-2.5 rounded-lg px-3.5 py-2.5 text-sm', TONES[tone], className)}>
      <Icon className="mt-0.5 size-4 shrink-0" />
      <div className="min-w-0 break-words">{children}</div>
    </div>
  )
}

/** A thin horizontal meter (0..1). Labelled next to it by the caller. */
export function Meter({ value, tone = 'brand', className }: { value: number; tone?: 'brand' | 'warn' | 'bad'; className?: string }) {
  const color = tone === 'brand' ? 'bg-brand-ink' : tone === 'warn' ? 'bg-warn' : 'bg-bad'
  return (
    <div className={cx('h-1.5 overflow-hidden rounded-full bg-subtle ring-1 ring-line ring-inset', className)} aria-hidden>
      <div className={cx('h-full rounded-full transition-[width]', color)} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
    </div>
  )
}

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cx('size-4 animate-spin text-ink-3', className)} />
}

export function EmptyState({
  icon: Icon,
  title,
  children,
  action,
}: {
  icon: ComponentType<{ className?: string }>
  title: string
  children?: ReactNode
  action?: ReactNode
}) {
  return (
    <div className="flex flex-col items-center px-6 py-14 text-center">
      <div className="grid size-11 place-items-center rounded-xl bg-subtle text-ink-2">
        <Icon className="size-5" />
      </div>
      <p className="mt-3 font-display text-base font-semibold text-ink">{title}</p>
      {children && <div className="mt-1 max-w-md text-sm text-ink-2">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

// ------------------------------------------------------------------ dialog
/** A modal confirmation built on <dialog>: focus trap and Esc come for free. */
export function ConfirmDialog({
  open,
  title,
  children,
  confirmLabel,
  danger,
  onConfirm,
  onClose,
}: {
  open: boolean
  title: string
  children: ReactNode
  confirmLabel: string
  danger?: boolean
  onConfirm: () => void
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    if (!d) return
    if (open && !d.open) d.showModal()
    if (!open && d.open) d.close()
  }, [open])
  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(e) => e.target === ref.current && onClose()}
      className="m-auto w-[min(480px,calc(100vw-32px))] rounded-2xl border border-line bg-surface p-0 text-ink shadow-2xl backdrop:bg-black/40"
    >
      <div className="p-6">
        <h2 className="font-display text-lg font-semibold">{title}</h2>
        <div className="mt-2 space-y-2 text-sm text-ink-2">{children}</div>
      </div>
      <div className="flex justify-end gap-2 border-t border-line bg-subtle px-6 py-3.5">
        <Button variant="secondary" onClick={onClose}>
          Cancel
        </Button>
        <Button
          variant={danger ? 'secondary' : 'primary'}
          className={danger ? '!border-bad/40 !text-bad' : ''}
          onClick={() => {
            onConfirm()
            onClose()
          }}
        >
          {confirmLabel}
        </Button>
      </div>
    </dialog>
  )
}

