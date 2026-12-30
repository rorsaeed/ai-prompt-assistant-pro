/**
 * Icon set.
 *
 * Every export keeps the name and the props it had, and draws one glyph, the same in every
 * design (the table is the measurements).
 *
 * This replaces rule F-3. F-3 kept the Flutter app's Material vectors because they do not
 * map onto another library's geometry, and the port's job was to look like the original.
 * One icon library serves the whole app: every glyph is the named
 * `lucide-react` icon, a stroke drawing on a 24-unit grid with round caps and joins, imported
 * one by one so the bundle carries only what is used. The one exception is the checked box,
 * which the factory draws itself (`icon-glyphs/design-icon.tsx`). Icons that differ only by
 * state (pinned, favourite, checked...) name different glyphs, so a colour change never
 * carries the state alone.
 *
 * `size` is a pixel box, as before. Omitted, the design's optical default applies
 * (Signal 16, Workbench 18), and the stroke follows the design's rule: density is the one
 * thing about an icon that still differs between the designs. `magic` draws the stroke with
 * Workbench's magic gradient and is a no-op in Signal. Glyphs whose meaning is horizontal
 * carry `data-icon-flip` and mirror under right-to-left (index.css).
 */
import {
  ArrowDownUp,
  ArrowLeftRight,
  ArrowUp,
  AudioLines,
  Ban,
  Bell,
  Bot,
  Braces,
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  CircleHelp,
  CircleMinus,
  CirclePlay,
  CirclePlus,
  CircuitBoard,
  Clapperboard,
  Clock,
  Cloud,
  Copy,
  Cpu,
  DatabaseZap,
  Dices,
  Download,
  EllipsisVertical,
  ExternalLink,
  FileText,
  FileVideo,
  FilterX,
  Folder,
  FolderInput,
  FolderOpen,
  FolderPlus,
  Gauge,
  Globe,
  GripVertical,
  Hash,
  History,
  House,
  Image,
  ImageOff,
  ImagePlay,
  ImagePlus,
  Images,
  Info,
  KeyRound,
  Keyboard,
  Layers,
  LibraryBig,
  Lightbulb,
  Link,
  Maximize2,
  MessageSquare,
  MessageSquarePlus,
  MessageSquareText,
  Minus,
  Monitor,
  Moon,
  Network,
  NotebookPen,
  Orbit,
  Palette,
  PanelRight,
  PanelRightOpen,
  PenTool,
  Pencil,
  Pin,
  Play,
  Plus,
  Pointer,
  RefreshCw,
  Route,
  Save,
  Search,
  SearchX,
  Server,
  Settings,
  Shapes,
  Shuffle,
  SlidersHorizontal,
  Sparkles,
  SprayCan,
  Square,
  Star,
  Sun,
  Tag,
  Terminal,
  TextCursorInput,
  Timer,
  Trash,
  Trash2,
  TriangleAlert,
  Upload,
  User,
  Users,
  Video,
  WandSparkles,
  Wrench,
  X,
  Zap,
  ZoomIn,
} from 'lucide-react'
import { APP_GLYPH, designIcon } from './icon-glyphs/design-icon'

export { IconDesignScope, MagicIconScope, type IconProps } from './icon-glyphs/design-icon'

/** Caption glyphs take a lighter stroke (spec §1). */
const CAPTION = { signal: 1.3, workbench: 1.4 } as const

// ── Navigation pane: the nine tabs ──
export const HomeIcon = designIcon({ glyph: House })
export const ChatIcon = designIcon({ glyph: MessageSquare })
export const ImageIcon = designIcon({ glyph: Image })
export const MovieIcon = designIcon({ glyph: Video })
export const DrawIcon = designIcon({ glyph: PenTool })
export const ExtensionIcon = designIcon({ glyph: TextCursorInput })
export const MosaicIcon = designIcon({ glyph: LibraryBig })
export const LibraryIcon = designIcon({ glyph: Layers })
export const SmartToyIcon = designIcon({ glyph: Bot })
export const AutoAwesomeIcon = designIcon({ glyph: Sparkles })

// ── Title bar and shell ──
export const SearchIcon = designIcon({ glyph: Search })
export const PaletteIcon = designIcon({ glyph: Palette })
export const HistoryIcon = designIcon({ glyph: History })
/** Settings panel collapsed. State pair with `ViewSidebarIcon`. */
export const MenuIcon = designIcon({ glyph: PanelRightOpen, flip: true })
/** Settings panel open. State pair with `MenuIcon`. */
export const ViewSidebarIcon = designIcon({ glyph: PanelRight, flip: true })
export const MinimizeIcon = designIcon({ glyph: Minus, stroke: CAPTION })
/** Window restored. State pair with `RestoreIcon`. */
export const MaximizeIcon = designIcon({ glyph: Square, stroke: CAPTION })
/** Window maximised. State pair with `MaximizeIcon`. */
export const RestoreIcon = designIcon({ glyph: Copy, stroke: CAPTION })
export const CloseIcon = designIcon({ glyph: X })

// ── Settings sidebar ──
export const SettingsIcon = designIcon({ glyph: Settings })
export const TuneIcon = designIcon({ glyph: SlidersHorizontal })
export const UploadFileIcon = designIcon({ glyph: Upload })
export const DeleteSweepIcon = designIcon({ glyph: Trash })
export const ExpandMoreIcon = designIcon({ glyph: ChevronDown })
export const ChevronRightIcon = designIcon({ glyph: ChevronRight, flip: true })
export const ChevronLeftIcon = designIcon({ glyph: ChevronLeft, flip: true })
export const CloudIcon = designIcon({ glyph: Cloud })
export const MemoryIcon = designIcon({ glyph: Cpu })
export const ArticleIcon = designIcon({ glyph: FileText })
export const RefreshIcon = designIcon({ glyph: RefreshCw })

// ── History panel ──
export const AddIcon = designIcon({ glyph: Plus })
export const CreateFolderIcon = designIcon({ glyph: FolderPlus })
/** Folder collapsed. State pair with `FolderOpenIcon`. */
export const FolderIcon = designIcon({ glyph: Folder })
/** Folder expanded. State pair with `FolderIcon`. */
export const FolderOpenIcon = designIcon({ glyph: FolderOpen })
export const MoreVertIcon = designIcon({ glyph: EllipsisVertical })
/** Pinned. State pair with `PushPinOutlineIcon`. */
export const PushPinIcon = designIcon({ glyph: { glyph: Pin, solid: true } })
/** Not pinned. State pair with `PushPinIcon`. */
export const PushPinOutlineIcon = designIcon({ glyph: Pin })
export const RenameIcon = designIcon({ glyph: Pencil })
export const MoveToFolderIcon = designIcon({ glyph: FolderInput, flip: true })
export const DeleteIcon = designIcon({ glyph: Trash2 })

// ── Chat messages ──
export const CopyIcon = designIcon({ glyph: Copy })
export const CheckIcon = designIcon({ glyph: Check })
export const CheckCircleIcon = designIcon({ glyph: CircleCheck })
/** Favourite. State pair with `StarBorderIcon`. */
export const StarFilledIcon = designIcon({ glyph: { glyph: Star, solid: true } })
/** Not chosen, not a favourite. State pair with `StarIcon` and `StarFilledIcon`. */
export const StarBorderIcon = designIcon({ glyph: Star })

// ── Composer ──
/** State pair with `StopIcon` on the send / stop button. Vertical, so never mirrored. */
export const SendIcon = designIcon({ glyph: ArrowUp, stroke: { signal: 2.3, workbench: 2.2 } })
/** State pair with `SendIcon`. */
export const StopIcon = designIcon({ glyph: { glyph: Square, solid: true } })
export const AddPhotoIcon = designIcon({ glyph: ImagePlus })
export const VideoLibraryIcon = designIcon({ glyph: Video })
export const AutoFixIcon = designIcon({ glyph: WandSparkles })
export const PsychologyIcon = designIcon({ glyph: Lightbulb })
export const DataObjectIcon = designIcon({ glyph: Braces })

// ── Status bar ──
export const SpeedIcon = designIcon({ glyph: Gauge })
export const TagIcon = designIcon({ glyph: Hash })
export const TimerIcon = designIcon({ glyph: Timer })
export const InfoIcon = designIcon({ glyph: Info })
export const ErrorIcon = designIcon({ glyph: CircleAlert })

// ── Markdown, system prompts, dialogs ──
export const PersonIcon = designIcon({ glyph: User })
export const OpenInNewIcon = designIcon({ glyph: ExternalLink })
export const OpenInFullIcon = designIcon({ glyph: Maximize2 })
export const SortIcon = designIcon({ glyph: ArrowDownUp })
export const FilterOffIcon = designIcon({ glyph: FilterX })
export const BuildIcon = designIcon({ glyph: Wrench })
export const SaveIcon = designIcon({ glyph: Save })
export const CategoryIcon = designIcon({ glyph: Shapes })
export const LabelIcon = designIcon({ glyph: Tag })
export const LightbulbIcon = designIcon({ glyph: Lightbulb })

// ── Theme mode: a state triple ──
export const LightModeIcon = designIcon({ glyph: Sun })
export const DarkModeIcon = designIcon({ glyph: Moon })
export const AutoModeIcon = designIcon({ glyph: Monitor })

// ── Navigation footer ──
export const KeyboardIcon = designIcon({ glyph: Keyboard })
export const ForumIcon = designIcon({ glyph: MessageSquareText })
export const ModelTrainingIcon = designIcon({ glyph: Cpu })

// ── History panel, palette, folder tree ──
export const ChatBubbleOutlineIcon = designIcon({ glyph: MessageSquare })
export const AddCommentIcon = designIcon({ glyph: MessageSquarePlus })
export const DragHandleIcon = designIcon({ glyph: GripVertical })
/** Checked. State pair with `CheckBoxBlankIcon`: a box filled in the caller's colour, the tick cut out of it. */
export const CheckBoxIcon = designIcon({ glyph: { app: APP_GLYPH } })
/** Empty. State pair with `CheckBoxIcon`. */
export const CheckBoxBlankIcon = designIcon({ glyph: Square })
export const HomeRoundedIcon = designIcon({ glyph: House })
export const TouchAppIcon = designIcon({ glyph: Pointer })
export const SearchOffIcon = designIcon({ glyph: SearchX })

// ── API settings dialog ──
export const KeyIcon = designIcon({ glyph: KeyRound })
/** State pair with `LinkOffIcon`. */
export const LinkIcon = designIcon({ glyph: Link })
export const DnsIcon = designIcon({ glyph: Server })
export const RouteIcon = designIcon({ glyph: Route })
export const ClearIcon = designIcon({ glyph: X })

// ── Data management ──
export const CleaningIcon = designIcon({ glyph: SprayCan })
export const DeleteForeverIcon = designIcon({ glyph: DatabaseZap })

// ── Recommended models ──
export const HubIcon = designIcon({ glyph: Network })
export const BoltIcon = designIcon({ glyph: Zap })
export const GroupsIcon = designIcon({ glyph: Users })
export const SwapHorizIcon = designIcon({ glyph: ArrowLeftRight })
export const DeveloperBoardIcon = designIcon({ glyph: CircuitBoard })
export const CloudQueueIcon = designIcon({ glyph: Cloud })

// ── Home ──
export const PsychologyAltIcon = designIcon({ glyph: BrainCircuit })
export const AddCircleOutlineIcon = designIcon({ glyph: CirclePlus })
export const CollectionsBookmarkIcon = designIcon({ glyph: LibraryBig })
export const AnalyticsIcon = designIcon({ glyph: Layers })
export const PhotoLibraryIcon = designIcon({ glyph: Images })
/** A Studio session that holds images and videos. */
export const ImageAndVideoIcon = designIcon({ glyph: ImagePlay })
export const MovieFilterIcon = designIcon({ glyph: Clapperboard })
/** State pair with `PauseIcon`. A media control, so never mirrored. */
export const PlayArrowIcon = designIcon({ glyph: Play })
export const ShuffleIcon = designIcon({ glyph: Shuffle })
export const ChatBubbleIcon = designIcon({ glyph: MessageSquare })

// ── Drop overlay, Image Studio, Video Studio ──
export const BlockIcon = designIcon({ glyph: Ban })
export const EditNoteIcon = designIcon({ glyph: NotebookPen })
export const DownloadIcon = designIcon({ glyph: Download })
export const ZoomInIcon = designIcon({ glyph: ZoomIn })
export const CasinoIcon = designIcon({ glyph: Dices })
export const VideocamIcon = designIcon({ glyph: Video })
export const BrokenImageIcon = designIcon({ glyph: ImageOff })
export const PlayCircleIcon = designIcon({ glyph: CirclePlay })
export const WarningIcon = designIcon({ glyph: TriangleAlert })

// ── SVG Studio ──
export const AnimationIcon = designIcon({ glyph: Orbit })
export const GifBoxIcon = designIcon({ glyph: ImagePlay })
export const VideoFileIcon = designIcon({ glyph: FileVideo })
export const TerminalIcon = designIcon({ glyph: Terminal })
export const ScheduleIcon = designIcon({ glyph: Clock })
export const GraphicEqIcon = designIcon({ glyph: AudioLines })
export const WarningAmberIcon = designIcon({ glyph: TriangleAlert })
export const RemoveCircleOutlineIcon = designIcon({ glyph: CircleMinus })
export const LanguageIcon = designIcon({ glyph: Globe })
export const HelpOutlineIcon = designIcon({ glyph: CircleHelp })

/** Same glyph as `CopyIcon`; kept so both names resolve. */
export const ContentCopyIcon = CopyIcon
/** The Settings page's Notifications section. */
export const NotificationsIcon = designIcon({ glyph: Bell })
