export type RequestPriority = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

export type RequestStatus =
  | 'PENDING_ADMIN'
  | 'REPORTED'
  | 'VALIDATED'
  | 'PRIORITIZED'
  | 'ASSIGNED'
  | 'EN_ROUTE'
  | 'ARRIVED'
  | 'COLLECTED'
  | 'VERIFIED'
  | 'COMPLETED'
  | 'MISSED'
  | 'REJECTED';

export type WasteType =
  | 'ORGANIC'
  | 'RECYCLABLE'
  | 'HAZARDOUS'
  | 'MIXED_MUNICIPAL'
  | 'CONSTRUCTION';

/** Result of the ML waste classifier (YOLO) on the citizen's photo. */
export interface AiWasteClassification {
  /** SafaiSaathi waste class: plastic, paper, glass, metal, organic, e-waste or mixed. */
  label: string;
  /** 0-1 */
  confidence: number;
  hazard: boolean;
  /** The form category this label maps to. */
  suggestedType: WasteType;
  /** True when the ML service ran its mock classifier (no YOLO model), so the label is not real. */
  isMock: boolean;
  /** True when nothing was detected in the photo and the label is only a fallback. */
  noDetection: boolean;
  modelVersion: string | null;
}

export interface PickupRequest {
  id: string;
  name: string;
  locationId: string;
  latitude: number;
  longitude: number;
  zone: string;
  wasteType: WasteType;
  quantityKg: number;
  priority: RequestPriority;
  priorityScore: number;
  /** Human-readable explanation from the ML priority engine, e.g. "Waiting time 27 h (+23.5 pts)". */
  priorityReasons?: string[];
  /** 'ML' when priority/priorityScore came from the ML service, 'RULES' for the local fallback. */
  prioritySource?: 'ML' | 'RULES';
  urgency: number; // 1 to 10
  waitingTime: number; // in minutes
  fillLevel?: number; // percentage 0-100 for smart bins
  status: RequestStatus;
  assignedVehicleId: string | null;
  createdAt: string;
  address?: string;
  isBin?: boolean;
  citizenName?: string;
  citizenPhone?: string;
  description?: string;
  imageUrl?: string;
  aiClassification?: AiWasteClassification;
  adminNotes?: string;
  proofImageUrl?: string;
  proofTimestamp?: string;
  arrivedAt?: string;
  collectedAt?: string;
  driverNotes?: string;
}

