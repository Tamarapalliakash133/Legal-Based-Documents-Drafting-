import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Copy, Download, Eye, FileUp, Pencil, Save, ShieldAlert, Sparkles, X } from 'lucide-react'
import { api, stream } from '../api'
import Markdown from './Markdown.jsx'

const secs = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`)
const STAGES = { researching: 'Checking standard clauses', drafting: 'Drafting' }

export default function Draft({ ws, draftId, docTypes, ocrReady, onSaved }) {
  const [workMode, setWorkMode] = useState('draft')
  const [docType, setDocType] = useState('rental_agreement')
  const [details, setDetails] = useState('')
  const [ocrText, setOcrText] = useState('')
  const [ocrName, setOcrName] = useState('')
  const [ocrBusy, setOcrBusy] = useState(false)
  const [ocrErr, setOcrErr] = useState('')
  const [drag, setDrag] = useState(false)
  const [title, setTitle] = useState('')
  const [content, setContent] = useState('')
  const [mode, setMode] = useState('preview')
  const [busy, setBusy] = useState(false)
  const [stage, setStage] = useState('')
  const [err, setErr] = useState('')
  const [meta, setMeta] = useState(null)
  const [saved, setSaved] = useState(false)
  const [copied, setCopied] = useState(false)
  const [reviewText, setReviewText] = useState('')
  const [jurisdiction, setJurisdiction] = useState('')
  const [reviewBusy, setReviewBusy] = useState(false)
  const [reviewReport, setReviewReport] = useState(null)
  const [reviewSources, setReviewSources] = useState([])
  const [acceptedRevisions, setAcceptedRevisions] = useState({})
  const [reviewMeta, setReviewMeta] = useState(null)
  const abortRef = useRef(null)
  const fileRef = useRef(null)
  const paperRef = useRef(null)

  useEffect(() => {
    if (!draftId) return
    api.draft(draftId).then((d) => {
      setTitle(d.title); setContent(d.content); setDetails(d.details || ''); if (d.doc_type) setDocType(d.doc_type)
      setReviewText(d.content || d.details || '')
      setSaved(true)
    })
  }, []) // eslint-disable-line

  useEffect(() => {
    if (busy && paperRef.current) paperRef.current.scrollTop = paperRef.current.scrollHeight
  }, [content, busy])

  const current = useMemo(() => docTypes.find((d) => d.id === docType), [docTypes, docType])

  const readFile = async (file) => {
    if (!file) return
    setOcrBusy(true); setOcrErr('')
    try {
      const r = await api.ocr(file)
      setOcrText(r.text); setOcrName(file.name)
      if (!r.text) setOcrErr('No text was found in that file. Try a clearer scan.')
      else if (r.warning) setOcrErr(r.warning)
    } catch (e) { setOcrErr(e.message) } finally { setOcrBusy(false) }
  }

  const generate = async () => {
    if (busy) return
    setBusy(true); setErr(''); setMeta(null); setSaved(false); setContent(''); setMode('preview'); setStage('researching')
    const ctrl = new AbortController(); abortRef.current = ctrl
    try {
      for await (const ev of stream('/drafts/generate', { workspace_id: ws.id, doc_type: docType, details, ocr_text: ocrText }, ctrl.signal)) {
        if (ev.type === 'status') setStage(ev.stage)
        else if (ev.type === 'token') setContent((c) => c + ev.text)
        else if (ev.type === 'replace') setContent(ev.text)
        else if (ev.type === 'error') setErr(ev.message)
        else if (ev.type === 'done') setMeta(ev)
      }
    } catch (e) { if (e.name !== 'AbortError') setErr(e.message) } finally { setBusy(false); setStage('') }
  }

  const runReview = async () => {
    if (reviewBusy) return
    const text = (reviewText || content || ocrText).trim()
    if (!text) return
    setReviewBusy(true); setErr(''); setReviewReport(null); setReviewSources([]); setReviewMeta(null)
    setAcceptedRevisions({})
    const ctrl = new AbortController(); abortRef.current = ctrl
    try {
      for await (const ev of stream('/drafts/review', {
        workspace_id: ws.id,
        draft_id: draftId || null,
        document_type: docType,
        jurisdiction,
        document_text: text,
      }, ctrl.signal)) {
        if (ev.type === 'status') setStage(ev.stage)
        else if (ev.type === 'result') {
          setReviewReport(ev.report)
          setReviewSources(ev.sources || [])
          setReviewMeta({ cached: ev.cached, latency_ms: ev.latency_ms })
        } else if (ev.type === 'error') setErr(ev.message)
      }
    } catch (e) {
      if (e.name !== 'AbortError') setErr(e.message)
    } finally {
      setReviewBusy(false); setStage('')
    }
  }

  const reportMarkdown = () => {
    if (!reviewReport) return ''
    const overall = reviewReport.overall
    const findings = reviewReport.findings.map((f) =>
      `### ${f.severity} - ${f.category}\n\n` +
      `**Clause:** ${f.clause || 'No exact clause identified'}\n\n` +
      `**Plain English:** ${f.plain_english}\n\n` +
      `**Risk:** ${f.risk}\n\n` +
      `**Party Impact:** ${f.party_impact}\n\n` +
      `**Suggested Action:** ${f.suggestion}\n\n` +
      (f.replacement ? `**Replacement:**\n\n${f.replacement}\n` : '')
    ).join('\n')
    const missing = reviewReport.missing_clauses.map((m) =>
      `- **${m.name}:** ${m.reason}${m.suggested_text ? `\n\n  Suggested text: ${m.suggested_text}` : ''}`
    ).join('\n')
    const conflicts = reviewReport.conflicts.map((c) =>
      `- **Conflict:** ${c.description}${c.locations ? `\n\n  Locations: ${c.locations}` : ''}`
    ).join('\n')
    const checklist = reviewReport.advocate_checklist.map((item) => `- ${item}`).join('\n')
    return `# LEGAL DOCUMENT RISK REVIEW\n\n` +
      `## Overall Risk: ${overall.risk_level} (${overall.risk_score}/100)\n\n${overall.summary}\n\n` +
      `## Clause-Level Findings\n\n${findings || 'No clause findings identified.'}\n\n` +
      `## Missing Clauses\n\n${missing || 'None identified.'}\n\n` +
      `## Conflicts\n\n${conflicts || 'None identified.'}\n\n` +
      `## Advocate Review Checklist\n\n${checklist || 'No checklist items identified.'}\n\n` +
      `## Disclaimer\n\n${reviewReport.disclaimer}`
  }

  const downloadReview = async () => {
    const title = derivedTitle()
    const blob = await api.pdf(`${title} - Risk Review`, reportMarkdown())
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${title.replace(/[^\w\- ]+/g, '').trim().replace(/\s+/g, '_') || 'document'}_risk_review.pdf`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const saveReview = async () => {
    if (!reviewReport) return
    await api.createReviewReport(ws.id, {
      draft_id: draftId || null,
      title: `${derivedTitle()} - Risk Review`,
      jurisdiction,
      document_text: (reviewText || content).trim().slice(0, 40000),
      report: reviewReport,
    })
  }

  const applyAcceptedRevisions = () => {
    if (!reviewReport) return
    let revised = reviewText || content
    for (const finding of reviewReport.findings) {
      if (!acceptedRevisions[finding.id] || !finding.clause || !finding.replacement) continue
      if (revised.includes(finding.clause)) {
        revised = revised.replace(finding.clause, finding.replacement)
      }
    }
    setContent(revised)
    setReviewText(revised)
    setSaved(false)
    setWorkMode('draft')
  }

  const derivedTitle = () => title.trim() || content.match(/^#\s+(.+)$/m)?.[1]?.trim() || current?.name || 'Untitled draft'

  const save = async () => {
    const t = derivedTitle()
    setTitle(t)
    const body = { title: t, doc_type: docType, details, content }
    const d = draftId ? await api.updateDraft(draftId, body) : await api.createDraft(ws.id, body)
    setSaved(true); onSaved(d.id)
  }

  const download = async () => {
    const blob = await api.pdf(derivedTitle(), content)
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob); a.download = `${derivedTitle().replace(/[^\w\- ]+/g, '').trim().replace(/\s+/g, '_') || 'draft'}.pdf`
    a.click(); URL.revokeObjectURL(a.href)
  }

  const copy = async () => {
    try { await navigator.clipboard.writeText(content); setCopied(true); setTimeout(() => setCopied(false), 1400) } catch { /* blocked */ }
  }

  const canGenerate = (details.trim() || ocrText.trim()) && !busy

  return (
    <section className="draft">
      <aside className="brief">
        <h2>{workMode === 'review' ? 'Review a document' : 'Draft a document'}</h2>
        <p className="lede">
          {workMode === 'review'
            ? 'Get clause-level risk findings, missing terms, conflicts, and balanced revision suggestions.'
            : 'Describe the facts or scan an existing document. Anything missing is left as a blank for you to fill in.'}
        </p>
        <div className="work-mode" role="tablist" aria-label="Document mode">
          <button className={workMode === 'draft' ? 'on' : ''} onClick={() => setWorkMode('draft')}>
            <Pencil size={14} /> Draft
          </button>
          <button className={workMode === 'review' ? 'on' : ''} onClick={() => setWorkMode('review')}>
            <ShieldAlert size={14} /> Risk Review
          </button>
        </div>

        {workMode === 'review' ? (
          <>
            <label htmlFor="review-text">Document text</label>
            <textarea id="review-text" rows={12} value={reviewText}
              onChange={(e) => setReviewText(e.target.value)}
              placeholder="Paste or edit the document you want to review..." />
            <label htmlFor="jurisdiction">Jurisdiction <span className="opt">optional</span></label>
            <input id="jurisdiction" value={jurisdiction} onChange={(e) => setJurisdiction(e.target.value)}
              placeholder="e.g. Karnataka, India" />
            <label htmlFor="review-type">Document type</label>
            <select id="review-type" value={docType} onChange={(e) => setDocType(e.target.value)}>
              {docTypes.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
            {!reviewText.trim() && (
              <div className="review-import">
                <button className="btn small wide" onClick={() => setReviewText(content || ocrText || details)}>
                  <FileUp size={14} /> Use the draft or scanned text
                </button>
              </div>
            )}
            <div className="row">
              <button className="btn primary wide" disabled={!reviewText.trim() || reviewBusy} onClick={runReview}>
                <ShieldAlert size={16} /> {reviewReport ? 'Run review again' : 'Analyze legal risks'}
              </button>
              {reviewBusy && <button className="btn ghost" onClick={() => abortRef.current?.abort()}>Stop</button>}
            </div>
          </>
        ) : (
          <>

        <label htmlFor="dt">Document type</label>
        <select id="dt" value={docType} onChange={(e) => setDocType(e.target.value)}>
          {docTypes.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
        </select>
        {current && <p className="hint">{current.hint}</p>}

        <label htmlFor="det">Details</label>
        <textarea id="det" rows={7} value={details} onChange={(e) => setDetails(e.target.value)}
          placeholder="Names of the parties, addresses, amounts, dates, special terms..." />

        <label>Or read from a scan</label>
        {ocrText ? (
          <div className="file-chip">
            <FileUp size={15} />
            <span>{ocrName} <small>{ocrText.length.toLocaleString()} characters read</small></span>
            <button className="mini" onClick={() => { setOcrText(''); setOcrName('') }} aria-label="Remove file"><X size={14} /></button>
          </div>
        ) : (
          <div className={`drop ${drag ? 'over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); readFile(e.dataTransfer.files[0]) }}
            onClick={() => fileRef.current?.click()} role="button" tabIndex={0}
            onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && fileRef.current?.click()}>
            <FileUp size={18} />
            <span>{ocrBusy ? 'Reading the document...' : 'Drop an image or PDF, or click to browse'}</span>
            {!ocrReady && <small>Image scanning needs PaddleOCR on the server. PDFs with selectable text still work.</small>}
            <input ref={fileRef} type="file" hidden accept="image/*,.pdf" onChange={(e) => { readFile(e.target.files[0]); e.target.value = '' }} />
          </div>
        )}
        {ocrErr && <p className="error" role="alert">{ocrErr}</p>}
        {ocrText && (
          <details className="ocr-review">
            <summary>Review extracted text</summary>
            <textarea rows={6} value={ocrText} onChange={(e) => setOcrText(e.target.value)} />
          </details>
        )}

        <div className="row">
          <button className="btn primary wide" disabled={!canGenerate} onClick={generate}>
            <Sparkles size={16} /> {content ? 'Generate again' : 'Generate draft'}
          </button>
          {busy && <button className="btn ghost" onClick={() => abortRef.current?.abort()}>Stop</button>}
        </div>
        {err && <p className="error" role="alert">{err}</p>}
          </>
        )}
      </aside>

      <div className="desk">
        <div className="desk-bar">
          <input className="title-input" value={title} onChange={(e) => { setTitle(e.target.value); setSaved(false) }}
            placeholder={current?.name || 'Untitled draft'} aria-label="Draft title" />
          {workMode === 'review' ? (
            <>
              <button className="btn small" onClick={downloadReview} disabled={!reviewReport}>
                <Download size={14} /> PDF report
              </button>
              <button className="btn small primary" onClick={saveReview} disabled={!reviewReport}>
                <Save size={14} /> Save report
              </button>
            </>
          ) : (
            <>
              <div className="seg" role="group" aria-label="View">
                <button className={mode === 'preview' ? 'on' : ''} onClick={() => setMode('preview')}><Eye size={14} /> Preview</button>
                <button className={mode === 'edit' ? 'on' : ''} onClick={() => setMode('edit')} disabled={busy}><Pencil size={14} /> Edit</button>
              </div>
              <button className="btn small" onClick={copy} disabled={!content}>{copied ? <><Check size={14} /> Copied</> : <><Copy size={14} /> Copy</>}</button>
              <button className="btn small" onClick={download} disabled={!content || busy}><Download size={14} /> PDF</button>
              <button className="btn small primary" onClick={save} disabled={!content || busy || saved}><Save size={14} /> {saved ? 'Saved' : 'Save'}</button>
            </>
          )}
        </div>

        <div className="desk-scroll" ref={paperRef}>
          <div className="paper">
            {workMode === 'review' ? (
              reviewBusy ? (
                <div className="review-loading">
                  <ShieldAlert size={28} />
                  <h3>{stage === 'retrieving' ? 'Checking legal references' : 'Analyzing clauses'}</h3>
                  <p><span className="dots"><i /><i /><i /></span> This may take a moment.</p>
                </div>
              ) : !reviewReport ? (
                <div className="paper-empty">
                  <p>Your risk report will appear here.</p>
                  <span /><span /><span className="short" />
                </div>
              ) : (
                <div className="review-report">
                  <div className="review-heading">
                    <div>
                      <p className="review-kicker">Legal Document Risk Review</p>
                      <h1>{title || current?.name || 'Untitled document'}</h1>
                    </div>
                    <div className={`risk-score ${reviewReport.overall.risk_level.toLowerCase()}`}>
                      <strong>{reviewReport.overall.risk_score}</strong>
                      <span>{reviewReport.overall.risk_level} risk</span>
                    </div>
                  </div>
                  <p className="review-summary">{reviewReport.overall.summary}</p>

                  <h2>Clause-Level Findings <span>{reviewReport.findings.length}</span></h2>
                  {reviewReport.findings.length === 0 ? (
                    <p className="fine">No clause-level findings were identified.</p>
                  ) : reviewReport.findings.map((finding) => (
                    <article className={`finding ${finding.severity.toLowerCase()}`} key={finding.id}>
                      <div className="finding-top">
                        <span className="finding-severity">{finding.severity}</span>
                        <span className="finding-category">{finding.category}</span>
                        {finding.replacement && (
                          <label className="revision-check">
                            <input type="checkbox"
                              checked={Boolean(acceptedRevisions[finding.id])}
                              onChange={(e) => setAcceptedRevisions((v) => ({ ...v, [finding.id]: e.target.checked }))} />
                            Accept revision
                          </label>
                        )}
                      </div>
                      {finding.clause && <blockquote>{finding.clause}</blockquote>}
                      {finding.plain_english && <p><strong>Plain English:</strong> {finding.plain_english}</p>}
                      {finding.risk && <p><strong>Risk:</strong> {finding.risk}</p>}
                      {finding.party_impact && <p><strong>Party Impact:</strong> {finding.party_impact}</p>}
                      {finding.suggestion && <p><strong>Suggested Action:</strong> {finding.suggestion}</p>}
                      {finding.replacement && (
                        <div className="replacement"><strong>Balanced Replacement</strong><p>{finding.replacement}</p></div>
                      )}
                      {finding.source_pages?.length > 0 && (
                        <p className="source-pages">Reference pages: {finding.source_pages.join(', ')}</p>
                      )}
                    </article>
                  ))}

                  {reviewReport.missing_clauses.length > 0 && (
                    <>
                      <h2>Missing or Weak Clauses</h2>
                      <div className="missing-list">
                        {reviewReport.missing_clauses.map((item, i) => (
                          <article key={i}><strong>{item.name}</strong><p>{item.reason}</p>{item.suggested_text && <code>{item.suggested_text}</code>}</article>
                        ))}
                      </div>
                    </>
                  )}

                  {reviewReport.conflicts.length > 0 && (
                    <>
                      <h2>Conflicts</h2>
                      <div className="missing-list">
                        {reviewReport.conflicts.map((item, i) => (
                          <article key={i}><strong>{item.description}</strong>{item.locations && <p>{item.locations}</p>}</article>
                        ))}
                      </div>
                    </>
                  )}

                  <h2>Advocate Review Checklist</h2>
                  <ul className="checklist">
                    {reviewReport.advocate_checklist.map((item, i) => <li key={i}>{item}</li>)}
                  </ul>
                  {reviewSources.length > 0 && (
                    <>
                      <h2>Retrieved References</h2>
                      <ul className="review-sources">
                        {reviewSources.map((source, i) => (
                          <li key={i}><code>{source.file}{source.page ? ` p.${source.page}` : ''}</code><span>{source.snippet}</span></li>
                        ))}
                      </ul>
                    </>
                  )}
                  <p className="review-disclaimer"><ShieldAlert size={15} /> {reviewReport.disclaimer}</p>
                  {Object.values(acceptedRevisions).some(Boolean) && (
                    <button className="btn primary apply-revisions" onClick={applyAcceptedRevisions}>
                      <Pencil size={14} /> Apply accepted revisions to draft
                    </button>
                  )}
                </div>
              )
            ) : (!content && !busy ? (
              <div className="paper-empty">
                <p>Your draft will appear here.</p>
                <span /><span /><span className="short" />
              </div>
            ) : mode === 'edit' ? (
              <textarea className="paper-edit" value={content} spellCheck
                onChange={(e) => { setContent(e.target.value); setSaved(false) }} aria-label="Draft text" />
            ) : (
              <div className="doc">
                <Markdown cite={false}>{content}</Markdown>
                {busy && <p className="stage"><span className="dots"><i /><i /><i /></span>{STAGES[stage] || 'Drafting'}</p>}
              </div>
            ))}
          </div>
        </div>

        <p className="fine desk-fine">
          {workMode === 'review'
            ? <>{reviewMeta?.latency_ms != null && <>{reviewMeta.cached ? 'From cache - ' : ''}reviewed in {secs(reviewMeta.latency_ms)}. </>}AI-assisted review. Have a qualified advocate review it before use.</>
            : <>{meta?.latency_ms != null && <>{meta.cached ? 'From cache - ' : ''}drafted in {secs(meta.latency_ms)}. </>}AI-generated draft. Have a qualified advocate review it before use.</>}
        </p>
      </div>
    </section>
  )
}
