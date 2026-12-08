/// <reference types="vite/client" />
import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowLeft, ArrowRight, ArrowUpRight, Check, Database, ImagePlus, LoaderCircle, Plus, Search, Shirt, SlidersHorizontal, Sparkles, Trash2, X, Pencil } from 'lucide-react'
import './style.css'
import { OutfitAdvice } from './OutfitAdvice'
import { ThemeToggle } from './ThemeToggle'
import { CATALOGUE_TITLE_NOTE, CompareModels, ModelSelect, Similar, type SearchModel } from './Discovery'

type Item = {id: number | string; name?: string; category?: string; category1?: string; category2?: string; category3?: string; text?: string; item_ID?: string; image_url: string; match_group?: "strong" | "similar"; match_reason?: string; score?: number}
type Model = {available: boolean; loaded: boolean; name: string; catalog_ready: boolean; adapted_available?: boolean}
type Suggestion = {category: string; category_confidence: number; garment: string; colour: string | null; colour_confidence: number; name: string}
type Tab = 'wardrobe' | 'search' | 'data' | 'compare'
const categories = ['Платья', 'Верх', 'Брюки', 'Юбки', 'Верхняя одежда', 'Обувь', 'Аксессуары', 'Другое']
const categoryNames: Record<string,string> = {dresses:'Платья', tops:'Верх', pants:'Брюки', skirts:'Юбки', jackets:'Жакеты'}
async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Не удалось выполнить запрос. Проверьте данные и соединение с сервером.')
  }
  return response.status === 204 ? undefined as T : response.json()
}
function App() {
  const [tab, setTab] = useState<Tab>('data')
  const [items, setItems] = useState<Item[]>([])
  const [similarItem, setSimilarItem] = useState<Item | null>(null)
  const [offset, setOffset] = useState(0)
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [model, setModel] = useState<Model | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [modal, setModal] = useState<Item | 'new' | null>(null)
  const [source, setSource] = useState('demo')
  const [mode, setMode] = useState<'text' | 'image'>('text')
  const [refinement, setRefinement] = useState('')
  const [searchModel, setSearchModel] = useState<SearchModel>('adapted')
  const [query, setQuery] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [searched, setSearched] = useState(false)
  const [photoTextRank, setPhotoTextRank] = useState(false)
  const [colourRank, setColourRank] = useState(false)
  const [searchNote, setSearchNote] = useState<string | null>(null)
  const [translation, setTranslation] = useState<string | null>(null)
  const [catalogSize, setCatalogSize] = useState(0)
  const [filter, setFilter] = useState('Все вещи')
  const [deleteItem, setDeleteItem] = useState<Item | null>(null)
  const [deleting, setDeleting] = useState(false)
  const requestId = useRef(0)
  useEffect(() => {api<{model: Model}>('/api/health').then(r => setModel(r.model)).catch(() => {})}, [refresh])
  useEffect(() => {
    const controller = new AbortController()
    requestId.current++
    setItems([]); setError(''); setSearched(false); setFilter('Все вещи')
    if (tab === 'search' || tab === 'compare') {setLoading(false); return () => controller.abort()}
    setLoading(true)
    const url = tab === 'data' ? `/api/data?offset=${offset}&limit=12` : '/api/wardrobe'
    api<{items: Item[]; total?: number}>(url, {signal: controller.signal}).then(r => {
      setItems(r.items); setTotal(r.total ?? r.items.length)
    }).catch(e => {if (!controller.signal.aborted) setError(e.message)}).finally(() => {if (!controller.signal.aborted) setLoading(false)})
    return () => controller.abort()
  }, [tab, offset, refresh])
  function navigate(value: Tab) {setSimilarItem(null); setTab(value); setError('')}
  async function search(event: React.FormEvent) {
    event.preventDefault()
    const id = ++requestId.current
    setLoading(true); setError(''); setItems([]); setSearched(false)
    const form = new FormData(); form.set('source', source)
    if (mode === 'text') form.set('text', query)
    else if (file) {form.set('image', file); form.set('model', searchModel); if (refinement.trim()) form.set('text', refinement.trim())}
    try {
      const result = await api<{items: Item[]; catalog_size: number; translation?: string; search_note?: string; ranking?: string}>('/api/search', {method:'POST',body: form})
      if (id === requestId.current) {setItems(result.items); setSearched(true); setCatalogSize(result.catalog_size); setTranslation(result.translation ?? null); setSearchNote(result.search_note ?? null); setColourRank(result.ranking === 'clip_colour'); setPhotoTextRank(result.ranking === 'photo_text')}
    } catch (e) {if (id === requestId.current) setError((e as Error).message)}
    finally {if (id === requestId.current) setLoading(false)}
  }
  async function remove() {
    if (!deleteItem) return
    setDeleting(true)
    try {await api(`/api/wardrobe/${deleteItem.id}`, {method:'DELETE'}); setDeleteItem(null); setRefresh(v => v+1)}
    catch(e) {setError((e as Error).message)}
    finally {setDeleting(false)}
  }
  const shown = filter === 'Все вещи' ? items : items.filter(i => i.category === filter)
  const grouped = tab === 'search' && shown.some(item => item.match_group)
  const sections = grouped ? [
    {title: 'Подходящие вещи', cards: shown.filter(item => item.match_group === 'strong')},
    {title: 'Похожие варианты', cards: shown.filter(item => item.match_group !== 'strong')},
  ] : [{title: '', cards: shown}]
  const title = tab === 'data' ? 'За кулисами гардероба' : tab === 'wardrobe' ? 'Всё, что вам нравится.' : 'Найдите ту самую вещь.'
  return <><header className="header"><a className="brand" href="#" onClick={e => {e.preventDefault(); navigate('wardrobe')}}><span className="brand-icon"><Shirt size={22}/></span><span>гардероб<span className="brand-dot">.</span></span></a><nav aria-label="Основная навигация">{([{id:'wardrobe',label:'Мой гардероб',icon:Shirt},{id:'search',label:'Поиск',icon:Search},{id:'data',label:'Данные',icon:Database},{id:'compare',label:'Сравнить модели',icon:SlidersHorizontal}] as const).map(({id,label,icon: Icon}) => <button key={id} className={tab===id?'active':''} onClick={() => navigate(id)}><Icon size={16}/>{label}</button>)}</nav><span className="local"><span/>{import.meta.env.VITE_PUBLIC_DEMO ? "Учебное демо" : "Локальное пространство"}</span><ThemeToggle/></header>
    <main>{import.meta.env.VITE_PUBLIC_DEMO && tab === "wardrobe" && <p className="notice">Это общий демонстрационный гардероб. Добавленные вещи видны всем посетителям, их можно изменить или удалить. Используйте учебные фотографии.</p>}{similarItem ? <Similar key={similarItem.id} item={similarItem} back={() => setSimilarItem(null)}/> : tab === 'compare' ? <CompareModels/> : <><div className="eyebrow"><span/>УМНЫЙ ГАРДЕРОБ / {tab === 'data' ? 'ИССЛЕДОВАНИЕ' : tab === 'search' ? 'ВИЗУАЛЬНЫЙ ПОИСК' : 'ЛИЧНАЯ КОЛЛЕКЦИЯ'}</div>
    <section className="intro"><div><h1>{title}</h1><p>{tab==='data' ? 'Реальные вещи. Настоящие данные. Изучите коллекцию Fashion200K,\nна которой строится поиск по изображениям и описаниям.' : tab==='wardrobe' ? 'Ваши вещи в одном месте. Добавляйте фотографии,\nсобирайте коллекцию и находите нужное за пару секунд.' : 'Опишите вещь или загрузите фотографию —\nнейросеть найдёт близкие варианты в выбранной коллекции.'}</p></div>{tab==='wardrobe' ? <button className="primary" onClick={() => setModal('new')}><Plus size={18}/>Добавить вещь</button> : <div className="intro-note"><Sparkles size={20}/><span>{tab==='data' ? <>От фотографии<br/>к пониманию</> : <>Изображение и текст<br/>в одном пространстве</>}</span></div>}</section>
    {tab==='data' && <><div className="dataset-banner"><div className="dataset-icon"><Database size={23}/></div><div><h2>Fashion200K <span>MARQO EDITION</span></h2><p>Изображения одежды и описания на английском языке</p></div><a href="https://huggingface.co/datasets/Marqo/fashion200k" target="_blank" rel="noreferrer">О датасете <ArrowUpRight size={16}/></a></div><div className="toolbar"><div className="collection-title">Обзор коллекции <span>{total.toLocaleString('ru-RU')} записей</span></div><span className="muted small">Показаны исходные метаданные</span></div><div className="notice">Описания могут содержать неточности. Поля category3 и text показаны без исправлений; происхождение подробных описаний не подтверждено.</div></>}
    {tab==='wardrobe' && <div className="toolbar"><div className="filters">{['Все вещи',...Array.from(new Set(items.map(i => i.category!)))].map(c => <button className={filter===c?'selected':''} key={c} onClick={() => setFilter(c)}>{c}</button>)}</div><span className="muted small">{items.length} вещей <SlidersHorizontal size={14}/></span></div>}
    {tab==='search' && <><form className="search-panel" onSubmit={search}><div className="search-settings"><div className="segmented"><button type="button" className={mode==='text'?'selected':''} onClick={() => setMode('text')}><Search size={16}/>По описанию</button><button type="button" className={mode==='image'?'selected':''} onClick={() => setMode('image')}><ImagePlus size={16}/>По фотографии</button></div><label>Искать в <select value={source} onChange={e => setSource(e.target.value)}><option value="demo">Демонстрационном каталоге</option><option value="wardrobe">Моём гардеробе</option></select></label>{mode==='image' && <ModelSelect value={searchModel} onChange={setSearchModel}/>}</div>{mode==='text' ? <div className="query"><Search size={22}/><input aria-label="Описание вещи на русском или английском" placeholder="Например, оливковое платье без рукавов" value={query} maxLength={500} onChange={e => setQuery(e.target.value)} required/><button className="primary" disabled={loading || !query.trim()}>Найти <ArrowRight size={17}/></button></div> : <div className="image-query"><label className="upload"><ImagePlus size={24}/><span>{file ? file.name : 'Выберите фотографию одной вещи'}</span><input aria-label="Фото для поиска" type="file" accept="image/jpeg,image/png,image/webp" onChange={e => setFile(e.target.files?.[0] ?? null)} required/></label><input aria-label="Уточнение к фотографии" placeholder="Цвет или рукав, например «без рукавов»" maxLength={500} value={refinement} onChange={e => setRefinement(e.target.value)}/><button className="primary" disabled={loading || !file}>Найти <ArrowRight size={17}/></button></div>}<p className="help">{mode==='text' ? 'Пишите по-русски или по-английски. Русское описание переводится на этом компьютере.' : 'Одна хорошо видимая вещь. JPEG, PNG или WebP, до 10 МБ.'}</p></form><div className="model-note"><span className={model?.available ? 'status-dot' : 'status-dot off'}/>{!model?.available ? 'Модель пока не подключена. Результаты поиска недоступны.' : mode==='image' && searchModel==='adapted' && !refinement.trim() ? 'CLIP ViT-B/32 · дообученные проекции изображений (comparison-001)' : mode==='image' && !refinement.trim() ? 'CLIP ViT-B/32 · исходная модель, без дообучения' : mode==='image' ? 'CLIP ViT-B/32 · исходная модель: уточнение текстом ранжируется без дообучения' : 'CLIP ViT-B/32 · исходная модель: по описанию дообучение не дало выигрыша (text-001)'}<span>Сходство — не вероятность совпадения</span></div>{loading && <p className="help">Первый запрос подготавливает признаки каталога и может занять около минуты.</p>}{searched && searchNote && <p>{searchNote}</p>}{searched && translation && <p className="help">Перевод запроса: <span lang="en">{translation}</span></p>}{searched && <div className="toolbar"><div className="collection-title">Результаты поиска <span>{items.length} из {catalogSize}</span></div><span className="muted small">{photoTextRank ? 'По фотографии и уточнению' : colourRank ? 'По сходству вещи и оттенка' : 'По убыванию косинусного сходства'}</span></div>}</>}
    {error && <div className="error" role="alert">{error}<button aria-label="Закрыть сообщение" onClick={() => setError('')}><X size={17}/></button></div>}
    {loading ? <div className="loading" role="status"><LoaderCircle className="spin" size={25}/><span>Загружаем {tab==='search'?'результаты':'коллекцию'}…</span></div> : <>{tab==='search' && shown.some(item => !item.name) && <p className="notice">{CATALOGUE_TITLE_NOTE}</p>}{sections.map(({title, cards}) => <section key={title}>{title && <h2>{title} · {cards.length}</h2>}{title && !cards.length && <p className="help">{title === "Подходящие вещи" ? "Среди показанных вещей нет уверенных совпадений." : "Все показанные вещи вошли в первую группу."}</p>}<div className="grid">{cards.map((item, index) => <article className="card" key={item.id}><div className="photo"><img src={item.image_url} alt={item.name || item.category3 || 'Предмет одежды'} loading="lazy" onError={e => {e.currentTarget.style.visibility='hidden'; e.currentTarget.parentElement?.classList.add('missing')}}/><span className="category-tag">{item.category || categoryNames[item.category1 || ''] || item.category1}</span>{tab==='search' && <span className="rank">{String(index+1).padStart(2,'0')}</span>}</div><div className="card-content"><h3>{item.name || item.category3}</h3>{tab==='wardrobe' && <OutfitAdvice item={item} wardrobe={items} onPhoto={other => {setSimilarItem(other); window.scrollTo(0,0)}}/>}{item.match_reason && <p className="help">{item.match_reason}</p>}{item.category2 && <p className="subcategory">{item.category2}</p>}{item.text && <details><summary>Описание из датасета <Plus size={13}/></summary><p>{item.text}</p></details>}<button className="similar-action" onClick={() => {setSimilarItem(item); window.scrollTo(0,0)}}><Search size={15}/>Найти похожее</button><div className="card-bottom">{item.item_ID ? <span className="item-id">ID {item.item_ID}</span> : <span className="item-id">Личная коллекция</span>}{item.score !== undefined && <span className="score" title={photoTextRank ? "Сходство с фотографией и уточнением" : colourRank ? "Оценка сходства с учётом цвета" : "Косинусное сходство эмбеддингов"}>{item.score.toFixed(3)}</span>}{tab==='wardrobe' && <div className="card-actions"><button aria-label={`Редактировать ${item.name}`} onClick={() => setModal(item)}><Pencil size={15}/></button><button aria-label={`Удалить ${item.name}`} onClick={() => setDeleteItem(item)}><Trash2 size={15}/></button></div>}</div></div></article>)}</div></section>)}{!shown.length && !error && <div className="empty"><span><Shirt size={34}/></span><h2>{tab==='wardrobe' ? 'У каждой коллекции есть начало' : tab==='search' && !searched ? 'Начните с описания или фотографии' : 'Здесь пока нет вещей'}</h2><p>{tab==='wardrobe' ? 'Добавьте первую вещь — фото и несколько слов о ней.' : tab==='search' && searched ? 'Добавьте вещи в гардероб или выберите демонстрационный каталог.' : 'Выберите источник поиска и расскажите, что ищете.'}</p>{tab==='wardrobe' && <button className="primary" onClick={() => setModal('new')}><Plus size={17}/>Добавить первую вещь</button>}</div>}</>}
    {tab==='data' && total>0 && <div className="pagination"><span>{offset+1}–{Math.min(offset+12,total)} <span className="muted">из {total.toLocaleString('ru-RU')}</span></span><div><button disabled={loading || offset===0} onClick={() => setOffset(v => Math.max(0,v-12))}><ArrowLeft size={16}/>Назад</button><button disabled={loading || offset+12>=total} onClick={() => setOffset(v => v+12)}>Далее<ArrowRight size={16}/></button></div></div>}
    </>}
    <footer><span>гардероб. <span className="muted">Меньше поисков. Больше любимых вещей.</span></span><span>Курсовой проект · Глубокое обучение</span></footer></main>
    {modal && <ItemModal item={modal} close={() => setModal(null)} saved={() => {setModal(null); setRefresh(v=>v+1)}}/>}
    {deleteItem && <div className="overlay"><section className="modal compact" role="dialog" aria-modal="true" aria-labelledby="delete-title"><h2 id="delete-title">Удалить вещь?</h2><p>«{deleteItem.name}» будет удалена из гардероба вместе с фотографией.</p><div className="modal-actions"><button className="secondary" disabled={deleting} onClick={() => setDeleteItem(null)}>Отмена</button><button className="primary" disabled={deleting} onClick={remove}>{deleting?'Удаляем…':'Удалить'}</button></div></section></div>}
  </>
}
function ItemModal({item, close, saved}: {item:Item | 'new'; close:()=>void; saved:()=>void}) {
  const [name, setName] = useState(item==='new'?'':item.name || '')
  const [category, setCategory] = useState(item==='new'?categories[0]:item.category || categories[0])
  const [file,setFile] = useState<File | null>(null)
  const [preview,setPreview] = useState('')
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const [suggestion,setSuggestion] = useState<Suggestion | null>(null)
  const [suggesting,setSuggesting] = useState(false)
  const [suggestError,setSuggestError] = useState('')
  const touched = useRef({name: false, category: false})
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {const old=document.body.style.overflow; document.body.style.overflow='hidden'; ref.current?.querySelector<HTMLInputElement>('input')?.focus(); return () => {document.body.style.overflow=old}}, [])
  useEffect(() => {if(!file)return; const url=URL.createObjectURL(file); setPreview(url); return () => URL.revokeObjectURL(url)}, [file])
  useEffect(() => {
    if (!file || item !== 'new') return
    const controller = new AbortController()
    setSuggestion(null); setSuggestError(''); setSuggesting(true)
    const form = new FormData(); form.set('image', file)
    api<Suggestion>('/api/suggest', {method:'POST', body:form, signal:controller.signal}).then(result => {
      setSuggestion(result)
      // Fill only the fields the user has not edited yet.
      if (!touched.current.name) setName(result.name)
      if (!touched.current.category && categories.includes(result.category)) setCategory(result.category)
    }).catch(e => {if (!controller.signal.aborted) setSuggestError((e as Error).message)})
      .finally(() => {if (!controller.signal.aborted) setSuggesting(false)})
    return () => controller.abort()
  }, [file, item])
  function applySuggestion() {if (suggestion) {setName(suggestion.name); setCategory(suggestion.category)}}
  async function save(e:React.FormEvent) {
    e.preventDefault(); setBusy(true); setError('')
    try {
      if (item==='new') {if(!file)throw new Error('Выберите фотографию'); const form=new FormData(); form.set('name',name); form.set('category',category); form.set('image',file); await api('/api/wardrobe',{method:'POST',body:form})}
      else await api(`/api/wardrobe/${item.id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,category})})
      saved()
    } catch(e) {setError((e as Error).message)} finally {setBusy(false)}
  }
  return <div className="overlay" ref={ref} onKeyDown={e => {
    if(e.key==='Escape' && !busy)close()
    if(e.key==='Tab'){const elements=ref.current?.querySelectorAll<HTMLElement>('button:not(:disabled), input, select'); if(elements?.length){const first=elements[0],last=elements[elements.length-1]; if(e.shiftKey && document.activeElement===first){e.preventDefault();last.focus()}else if(!e.shiftKey && document.activeElement===last){e.preventDefault();first.focus()}}}
  }}><section className="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title"><div className="modal-heading"><h2 id="modal-title">{item==='new'?'Новая вещь':'Редактировать вещь'}</h2><button aria-label="Закрыть" onClick={close} disabled={busy}><X size={20}/></button></div><p className="muted">Маленькая часть вашего личного стиля.</p><form onSubmit={save}>{item==='new' && <label className="upload modal-upload">{preview?<img src={preview} alt="Выбранная фотография"/>:<><ImagePlus size={32}/><strong>Добавить фотографию</strong><span>JPEG, PNG, WebP · до 10 МБ</span></>}<input aria-label="Фотография вещи" type="file" accept="image/jpeg,image/png,image/webp" required onChange={e => setFile(e.target.files?.[0] ?? null)}/></label>}<label className="field">Название<input value={name} onChange={e=>{touched.current.name=true; setName(e.target.value)}} maxLength={120} placeholder="Например, любимое зелёное платье" required/></label><label className="field">Категория<select value={category} onChange={e=>{touched.current.category=true; setCategory(e.target.value)}}>{categories.map(c=><option key={c}>{c}</option>)}</select></label>{item==='new' && (suggesting ? <p className="help suggestion" role="status"><LoaderCircle className="spin" size={14}/>Нейросеть рассматривает фото…</p> : suggestion ? <p className="help suggestion"><Sparkles size={14}/><span>CLIP предлагает: «{suggestion.name}», {suggestion.category} · доля {Math.round(suggestion.category_confidence*100)}% среди вариантов. Проверьте перед сохранением.</span>{(name!==suggestion.name || category!==suggestion.category) && <button type="button" className="link-button" onClick={applySuggestion}>Подставить</button>}</p> : suggestError ? <p className="help">Автоопределение недоступно: {suggestError}</p> : null)}{error && <div className="error" role="alert">{error}</div>}<div className="modal-actions"><button type="button" className="secondary" disabled={busy} onClick={close}>Отмена</button><button className="primary" disabled={busy || !name.trim()}>{busy?<LoaderCircle className="spin" size={17}/>:<Check size={17}/>}Сохранить</button></div></form></section></div>
}
createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>)
