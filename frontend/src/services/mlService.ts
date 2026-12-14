/**
 * Client for the SafaiSaathi ML service (safaisaathi_ai_Master, FastAPI).
 *
 * Translates the frontend's PickupRequest / Vehicle shapes into the AI contracts
 * (WasteRequest, RoutingRequest) and back. Every call returns null when the service
 * is unreachable or rejects the input, so callers can fall back to local logic.
 */
import type { PickupRequest, RequestPriority, WasteType } from '../types/request';
import type { Vehicle } from '../types/vehicle';
import type { Location } from '../types/location';
import { ML_API_URL, requestJson } from './apiClient';

interface Envelope<T> {
  request_id: string;
  model_version: string | null;
  generated_at: string;
  data: T;
  warnings: string[];
}

export interface MlPriority {
  score: number;
  priority: RequestPriority;
  reasons: string[];
}

interface ScoredOut {
  item_id: string;
  item_type: string;
  rank: number;
  score: number;
  priority_level: 'low' | 'medium' | 'high' | 'critical';
  reasons: string[];
}

interface RouteOut {
  vehicle_id: string;
  stops: { stop_id: string }[];
  distance_km: number;
  duration_min: number;
}

export interface MlRoutePlan {
  /** vehicleId -> request ids in visiting order */
  orderedStops: Record<string, string[]>;
  droppedRequestIds: string[];
  totalDistanceKm: number;
}

// AI waste classes: plastic, paper, glass, metal, organic, e-waste, mixed.
const WASTE_CLASS: Record<WasteType, { waste_class: string; hazard_flag: boolean }> = {
  ORGANIC: { waste_class: 'organic', hazard_flag: false },
  RECYCLABLE: { waste_class: 'plastic', hazard_flag: false },
  HAZARDOUS: { waste_class: 'e-waste', hazard_flag: true },
  MIXED_MUNICIPAL: { waste_class: 'mixed', hazard_flag: false },
  CONSTRUCTION: { waste_class: 'mixed', hazard_flag: false }
};

// Only infer a zone type from explicit keywords; otherwise the factor is reported as missing.
const ZONE_KEYWORDS: [RegExp, string][] = [
  [/hospital|clinic|medical|dispensary/i, 'hospital'],
  [/school|college|university|campus/i, 'school'],
  [/market|mandi|bazaar|bazar/i, 'market'],
  [/industrial|factory|midc|warehouse/i, 'industrial'],
  [/mall|commercial|office|business park/i, 'commercial'],
  [/\bpark\b|garden|playground/i, 'park'],
  [/society|apartment|residen|housing|colony|chawl/i, 'residential']
];

const CLOSED: PickupRequest['status'][] = ['COLLECTED', 'VERIFIED', 'COMPLETED', 'MISSED', 'REJECTED'];

function inferZoneType(r: PickupRequest): string | undefined {
  const text = [r.name, r.address, r.description].filter(Boolean).join(' ');
  return ZONE_KEYWORDS.find(([re]) => re.test(text))?.[1];
}

function severityFromUrgency(urgency: number): 'low' | 'medium' | 'high' {
  if (urgency >= 7) return 'high';
  if (urgency >= 4) return 'medium';
  return 'low';
}

function toIsoWithZone(value: string): string {
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? new Date().toISOString() : d.toISOString();
}

export function isScorable(r: PickupRequest): boolean {
  return !CLOSED.includes(r.status);
}

class MlService {
  /** Explainable priority for each open request. Returns null if the ML service is unavailable. */
  public async scoreRequests(requests: PickupRequest[]): Promise<Map<string, MlPriority> | null> {
    const open = requests.filter(isScorable);
    if (open.length === 0) return new Map();

    const body = {
      requests: open.map(r => {
        const cls = WASTE_CLASS[r.wasteType] ?? WASTE_CLASS.MIXED_MUNICIPAL;
        return {
          request: {
            request_id: r.id,
            location: { lat: r.latitude, lng: r.longitude },
            category: cls.waste_class,
            status: r.status.toLowerCase(),
            created_at: toIsoWithZone(r.createdAt),
            severity: severityFromUrgency(r.urgency || 5),
            source: r.isBin ? 'smart_bin' : 'citizen'
          },
          zone_type: inferZoneType(r),
          waste_class: cls.waste_class,
          hazard_flag: cls.hazard_flag
        };
      })
    };

    try {
      const env = await requestJson<Envelope<{ ranked: ScoredOut[] }>>(
        `${ML_API_URL}/ml/priority`,
        { method: 'POST', body: JSON.stringify(body) },
        5000
      );
      const out = new Map<string, MlPriority>();
      for (const s of env.data.ranked) {
        out.set(s.item_id, {
          score: Math.round(s.score),
          priority: s.priority_level.toUpperCase() as RequestPriority,
          reasons: s.reasons
        });
      }
      return out;
    } catch (err) {
      console.warn('[ML] priority scoring unavailable:', err);
      return null;
    }
  }

  /** OR-Tools CVRP over the given vehicles and requests. Returns null if the ML service is unavailable. */
  public async optimizeRoutes(
    requests: PickupRequest[],
    vehicles: Vehicle[],
    depot: Location
  ): Promise<MlRoutePlan | null> {
    if (requests.length === 0 || vehicles.length === 0) return null;

    const body = {
      depot: { depot_id: depot.id, location: { lat: depot.latitude, lng: depot.longitude } },
      vehicles: vehicles.map(v => ({
        vehicle_id: v.id,
        capacity_kg: Math.max(1, v.capacityKg),
        type: v.type,
        status: v.status,
        location: { lat: v.latitude, lng: v.longitude }
      })),
      stops: requests.map(r => ({
        stop_id: r.id,
        location: { lat: r.latitude, lng: r.longitude },
        demand_kg: Math.max(0, r.quantityKg),
        service_time_min: 5
      })),
      start_time: new Date().toISOString()
    };

    try {
      const env = await requestJson<
        Envelope<{ routes: RouteOut[]; dropped_stop_ids: string[]; total_distance_km: number }>
      >(`${ML_API_URL}/ml/route-optimize`, { method: 'POST', body: JSON.stringify(body) }, 20000);

      const requestIds = new Set(requests.map(r => r.id));
      const orderedStops: Record<string, string[]> = {};
      for (const route of env.data.routes) {
        orderedStops[route.vehicle_id] = route.stops
          .map(s => s.stop_id)
          .filter(id => requestIds.has(id));
      }
      return {
        orderedStops,
        droppedRequestIds: env.data.dropped_stop_ids,
        totalDistanceKm: env.data.total_distance_km
      };
    } catch (err) {
      console.warn('[ML] route optimization unavailable, using local heuristic:', err);
      return null;
    }
  }
}

export const mlService = new MlService();
