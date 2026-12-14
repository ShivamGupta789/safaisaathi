import type { PickupRequest } from '../types/request';
import { notificationService } from './notificationService';
import { ApiError, BACKEND_API_URL, requestJson } from './apiClient';
import { mlService } from './mlService';

const STORAGE_KEY = 'safaisaathi_pickup_requests_v1';
const SYNCED_ONCE_KEY = 'safaisaathi_backend_synced_once_v1';
const POLL_INTERVAL_MS = 3000;
const PRIORITY_REFRESH_MS = 30000;

type ListResponse = { success: boolean; data: PickupRequest[] };

function newestFirst(list: PickupRequest[]): PickupRequest[] {
  return [...list].sort(
    (a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime()
  );
}

/**
 * Source of truth for pickup requests on every portal.
 *
 * The public API is synchronous (pages read it on a timer): reads come from an
 * in-memory cache that is mirrored to localStorage. Underneath, the cache is kept
 * in sync with the Express backend (/api/requests): every local change is pushed,
 * and the server list is polled so other tabs and devices see each other's changes.
 * When the backend is unreachable the app keeps working locally and retries.
 */
class RequestService {
  private requests: PickupRequest[] = [];

  // --- backend sync state
  private localRevision = 0;                              // bumped on every local change
  private unsynced = new Map<string, PickupRequest>();     // id -> latest copy not yet saved
  private pendingDeletes = new Set<string>();
  private flushing = false;
  private pulling = false;
  private backendOnline: boolean | null = null;

  // --- ML priority state
  private lastPriorityRefresh = 0;

  constructor() {
    this.init();
  }

  private init() {
    if (typeof window !== 'undefined') {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (stored) {
        try {
          const parsed = JSON.parse(stored);
          if (Array.isArray(parsed)) {
            // Filter out old fake static seeds (REQ-101..105, BIN-201..205) if they exist
            this.requests = parsed.filter(
              r => !r.id.startsWith('REQ-10') && !r.id.startsWith('BIN-20')
            );
            this.persist();
          }
        } catch {
          // ignore
        }
      }

      void this.pullFromServer();
      setInterval(() => void this.pullFromServer(), POLL_INTERVAL_MS);
    }
  }

  private persist() {
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(this.requests));
      } catch (err) {
        // Quota exceeded (e.g. many photos): the backend still holds the data, so keep going.
        console.warn('[requests] local cache not saved:', err);
      }
    }
  }

  // ------------------------------------------------------------------ backend sync

  /** True/false once the backend has answered (or failed); null before the first attempt. */
  public isBackendOnline(): boolean | null {
    return this.backendOnline;
  }

  /** Record a local change to one request: cache + localStorage now, backend asynchronously. */
  private commit(target: PickupRequest) {
    this.localRevision++;
    this.persist();
    this.unsynced.set(target.id, { ...target });
    void this.flushUnsynced();
  }

  private async flushUnsynced() {
    if (this.flushing) return;
    this.flushing = true;
    try {
      for (const id of [...this.pendingDeletes]) {
        try {
          await requestJson(`${BACKEND_API_URL}/requests/${encodeURIComponent(id)}`, {
            method: 'DELETE'
          });
        } catch (err) {
          if (!(err instanceof ApiError && err.status === 404)) throw err;
        }
        this.pendingDeletes.delete(id);
      }

      // Keep going until nothing new was queued while we were saving.
      while (this.unsynced.size > 0) {
        for (const [id, copy] of [...this.unsynced]) {
          await requestJson(`${BACKEND_API_URL}/requests/${encodeURIComponent(id)}`, {
            method: 'PUT',
            body: JSON.stringify(copy)
          });
          // Only clear it if no newer local change replaced it in the meantime.
          if (this.unsynced.get(id) === copy) this.unsynced.delete(id);
        }
      }
      this.backendOnline = true;
    } catch {
      this.backendOnline = false; // retried on the next poll
    } finally {
      this.flushing = false;
    }
  }

  private async pullFromServer() {
    if (this.pulling) return;
    this.pulling = true;
    try {
      await this.flushUnsynced();
      if (this.unsynced.size > 0 || this.pendingDeletes.size > 0) return; // still offline

      const revisionAtStart = this.localRevision;
      const res = await requestJson<ListResponse>(`${BACKEND_API_URL}/requests`, {}, 5000);
      this.backendOnline = true;

      // A local change happened while we were fetching: the next poll picks it up.
      if (this.localRevision !== revisionAtStart || this.unsynced.size > 0) return;

      const server = Array.isArray(res.data) ? res.data : [];

      // First successful sync from this browser: upload requests it created offline.
      if (typeof window !== 'undefined' && !localStorage.getItem(SYNCED_ONCE_KEY)) {
        localStorage.setItem(SYNCED_ONCE_KEY, '1');
        const serverIds = new Set(server.map(r => r.id));
        const localOnly = this.requests.filter(r => !serverIds.has(r.id));
        if (localOnly.length > 0) {
          localOnly.forEach(r => this.unsynced.set(r.id, { ...r }));
          this.requests = newestFirst([...server, ...localOnly]);
          this.persist();
          void this.flushUnsynced();
          return;
        }
      }

      this.requests = newestFirst(server);
      this.persist();
    } catch {
      this.backendOnline = false;
    } finally {
      this.pulling = false;
    }
  }

  // ------------------------------------------------------------------ ML priority

  /**
   * Re-score open requests with the ML priority engine (explainable 0-100 score).
   * Throttled; pass force=true to run immediately. Keeps existing values if ML is down.
   */
  public async refreshPriorities(force = false, onlyIds?: string[]): Promise<void> {
    const now = Date.now();
    if (!force && now - this.lastPriorityRefresh < PRIORITY_REFRESH_MS) return;
    if (!onlyIds) this.lastPriorityRefresh = now;

    const candidates = onlyIds
      ? this.requests.filter(r => onlyIds.includes(r.id))
      : this.requests;
    const scores = await mlService.scoreRequests(candidates);
    if (!scores) return;

    for (const [id, ml] of scores) {
      const target = this.requests.find(r => r.id === id);
      if (!target) continue;
      const changed =
        target.priorityScore !== ml.score ||
        target.priority !== ml.priority ||
        target.prioritySource !== 'ML' ||
        JSON.stringify(target.priorityReasons ?? []) !== JSON.stringify(ml.reasons);
      if (!changed) continue;
      target.priorityScore = ml.score;
      target.priority = ml.priority;
      target.priorityReasons = ml.reasons;
      target.prioritySource = 'ML';
      this.commit(target);
    }
  }

  // ------------------------------------------------------------------ reads

  public getRequests(): PickupRequest[] {
    return [...this.requests];
  }

  public getCitizenRequests(phone?: string): PickupRequest[] {
    if (phone) {
      return this.requests.filter(r => r.citizenPhone === phone);
    }
    return [...this.requests];
  }

  public getRequestsByVehicle(vehicleId: string): PickupRequest[] {
    return this.requests.filter(r => r.assignedVehicleId === vehicleId);
  }

  public getPendingRequests(): PickupRequest[] {
    return this.requests.filter(r => r.status === 'PENDING_ADMIN');
  }

  public getApprovedRequests(): PickupRequest[] {
    return this.requests.filter(
      r =>
        r.status === 'VALIDATED' ||
        r.status === 'PRIORITIZED' ||
        r.status === 'ASSIGNED' ||
        r.status === 'EN_ROUTE' ||
        r.status === 'ARRIVED' ||
        r.status === 'COLLECTED'
    );
  }

  // ------------------------------------------------------------------ writes

  public createRequest(newReq: PickupRequest): PickupRequest {
    const stored: PickupRequest = { ...newReq, prioritySource: newReq.prioritySource ?? 'RULES' };
    // Check if duplicate exists
    const existingIndex = this.requests.findIndex(r => r.id === stored.id);
    if (existingIndex >= 0) {
      this.requests[existingIndex] = stored;
    } else {
      this.requests = [stored, ...this.requests];
    }
    this.commit(stored);
    // Replace the form's rule-based priority with the ML engine's explainable score.
    void this.refreshPriorities(true, [stored.id]);
    return stored;
  }

  public updateRequestStatus(
    id: string,
    status: PickupRequest['status'],
    adminNotes?: string
  ): PickupRequest | null {
    const target = this.requests.find(r => r.id === id);
    if (!target) return null;
    target.status = status;
    if (adminNotes !== undefined) {
      target.adminNotes = adminNotes;
    }
    this.commit(target);
    return { ...target };
  }

  /**
   * Approve a pending request. The ML score is kept; `priorityScore` only overrides it
   * when given explicitly (or when no score exists yet).
   */
  public approveRequest(
    id: string,
    priorityScore?: number,
    adminNotes?: string
  ): PickupRequest | null {
    const target = this.requests.find(r => r.id === id);
    if (!target) return null;
    target.status = 'PRIORITIZED';
    if (priorityScore !== undefined) {
      target.priorityScore = priorityScore;
      target.prioritySource = 'RULES';
    } else if (!target.priorityScore) {
      target.priorityScore = 80;
    }
    if (adminNotes) {
      target.adminNotes = adminNotes;
    }
    this.commit(target);
    return { ...target };
  }

  public approveAllPending(): PickupRequest[] {
    this.requests = this.requests.map(r => {
      if (r.status === 'PENDING_ADMIN') {
        const approved: PickupRequest = {
          ...r,
          status: 'PRIORITIZED',
          priorityScore: r.priorityScore || 80
        };
        this.unsynced.set(approved.id, { ...approved });
        return approved;
      }
      return r;
    });
    this.localRevision++;
    this.persist();
    void this.flushUnsynced();
    return [...this.requests];
  }

  public rejectRequest(id: string, reason?: string): PickupRequest | null {
    const target = this.requests.find(r => r.id === id);
    if (!target) return null;
    target.status = 'REJECTED';
    if (reason) {
      target.adminNotes = reason;
    }
    this.commit(target);
    return { ...target };
  }

  public allocateVehicle(requestId: string, vehicleId: string): PickupRequest | null {
    const target = this.requests.find(r => r.id === requestId);
    if (!target) return null;
    target.assignedVehicleId = vehicleId;
    target.status = 'ASSIGNED';
    this.commit(target);
    return { ...target };
  }

  public deallocateVehicle(requestId: string): PickupRequest | null {
    const target = this.requests.find(r => r.id === requestId);
    if (!target) return null;
    target.assignedVehicleId = null;
    target.status = 'PRIORITIZED';
    this.commit(target);
    return { ...target };
  }

  // Driver lifecycle: 1. En Route
  public markEnRoute(requestId: string, vehicleId: string, driverName: string = 'Driver'): PickupRequest | null {
    const target = this.requests.find(r => r.id === requestId);
    if (!target) return null;
    target.status = 'EN_ROUTE';
    target.assignedVehicleId = vehicleId;
    this.commit(target);

    notificationService.emit({
      type: 'TRIP_STARTED',
      requestId: target.id,
      vehicleId,
      driverName,
      customerName: target.citizenName,
      customerAddress: target.address || target.name,
      title: `Truck ${vehicleId} is En Route`,
      message: `Driver ${driverName} is on the way to ${target.address || target.name} for waste pickup.`
    });

    return { ...target };
  }

  // Driver lifecycle: 2. Arrived at Customer Location (Triggers POPUP to Admin & User)
  public markArrived(requestId: string, vehicleId: string, driverName: string = 'Driver', driverPhone?: string): PickupRequest | null {
    const target = this.requests.find(r => r.id === requestId);
    if (!target) return null;
    target.status = 'ARRIVED';
    target.arrivedAt = new Date().toISOString();
    this.commit(target);

    // Broadcast pop-up notification across all portals
    notificationService.emit({
      type: 'VEHICLE_ARRIVED',
      requestId: target.id,
      vehicleId,
      driverName,
      driverPhone,
      customerName: target.citizenName,
      customerAddress: target.address || target.name,
      title: `🚚 Truck ${vehicleId} Has Arrived!`,
      message: `Driver ${driverName} (${vehicleId}) has reached the pickup location at ${target.address || target.name}.`
    });

    return { ...target };
  }

  // Driver lifecycle: 3. Collect Trash & Upload Proof Photo
  public uploadCollectionProof(
    requestId: string,
    proofImageUrl: string,
    collectedWeightKg?: number,
    driverNotes?: string,
    vehicleId: string = 'TRUCK',
    driverName: string = 'Driver'
  ): PickupRequest | null {
    const target = this.requests.find(r => r.id === requestId);
    if (!target) return null;
    target.status = 'COLLECTED';
    target.proofImageUrl = proofImageUrl;
    target.proofTimestamp = new Date().toISOString();
    target.collectedAt = new Date().toISOString();
    if (collectedWeightKg !== undefined && collectedWeightKg > 0) {
      target.quantityKg = collectedWeightKg;
    }
    if (driverNotes) {
      target.driverNotes = driverNotes;
    }
    this.commit(target);

    // Broadcast collection photo proof across portals
    notificationService.emit({
      type: 'COLLECTION_COMPLETED',
      requestId: target.id,
      vehicleId,
      driverName,
      customerName: target.citizenName,
      customerAddress: target.address || target.name,
      proofImageUrl,
      title: `📸 Waste Collected & Photo Uploaded!`,
      message: `Driver ${driverName} collected ${target.quantityKg}kg of ${target.wasteType} waste and verified with photo proof.`
    });

    return { ...target };
  }

  // Driver lifecycle: 4. Complete Request & Trip
  public completeRequest(requestId: string): PickupRequest | null {
    const target = this.requests.find(r => r.id === requestId);
    if (!target) return null;
    target.status = 'COMPLETED';
    this.commit(target);
    return { ...target };
  }

  public deleteRequest(id: string): boolean {
    const initialLen = this.requests.length;
    this.requests = this.requests.filter(r => r.id !== id);
    if (this.requests.length !== initialLen) {
      this.localRevision++;
      this.unsynced.delete(id);
      this.pendingDeletes.add(id);
      this.persist();
      void this.flushUnsynced();
      return true;
    }
    return false;
  }

  public clearAllRequests(): PickupRequest[] {
    this.requests.forEach(r => this.pendingDeletes.add(r.id));
    this.unsynced.clear();
    this.requests = [];
    this.localRevision++;
    this.persist();
    void this.flushUnsynced();
    return [];
  }
}

export const requestService = new RequestService();
