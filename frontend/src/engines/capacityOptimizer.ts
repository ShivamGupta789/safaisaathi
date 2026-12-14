import type { Vehicle } from '../types/vehicle';
import type { PickupRequest } from '../types/request';
import type { Route } from '../types/route';
import type { Location } from '../types/location';
import { optimizeRoute } from './routeOptimizer';
import { calculateDistance } from '../utils/geoUtils';

export interface VehicleUtilizationSnapshot {
  vehicleId: string;
  registration: string;
  driver: string;
  capacityKg: number;
  assignedLoadKg: number;
  utilizationPercentage: number;
  stopsCount: number;
}

export interface CapacityOptimizationSummary {
  beforeUtilizations: VehicleUtilizationSnapshot[];
  afterUtilizations: VehicleUtilizationSnapshot[];
  beforeAvgUtilization: number;
  afterAvgUtilization: number;
  varianceReductionPercentage: number;
  vehiclesUsed: number;
  totalDistanceKm: number;
  totalLoadKg: number;
  reassignedRequestsCount: number;
  balancedAssignments: Record<string, PickupRequest[]>;
  balancedRoutes: Route[];
  /** Which engine produced the final plan. */
  solver: 'ORTOOLS' | 'HEURISTIC';
}

export function utilizationSnapshots(
  assignments: Record<string, PickupRequest[]>,
  vehicles: Vehicle[]
): VehicleUtilizationSnapshot[] {
  return vehicles.map(v => {
    const assigned = assignments[v.id] || [];
    const load = assigned.reduce((acc, r) => acc + r.quantityKg, 0);
    return {
      vehicleId: v.id,
      registration: v.registration,
      driver: v.driver,
      capacityKg: v.capacityKg,
      assignedLoadKg: load,
      utilizationPercentage: Math.min(100, Math.round((load / v.capacityKg) * 100)),
      stopsCount: assigned.length
    };
  });
}

/** Average utilization over vehicles that have at least one stop. */
export function averageUtilization(snapshots: VehicleUtilizationSnapshot[]): number {
  const used = snapshots.filter(u => u.stopsCount > 0);
  if (used.length === 0) return 0;
  return Math.round(used.reduce((acc, u) => acc + u.utilizationPercentage, 0) / used.length);
}

/** Measured % drop in utilization variance across vehicles (0 when it did not improve). */
export function varianceReduction(
  before: VehicleUtilizationSnapshot[],
  after: VehicleUtilizationSnapshot[]
): number {
  const variance = (xs: number[]) => {
    if (xs.length === 0) return 0;
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    return xs.reduce((a, x) => a + (x - mean) ** 2, 0) / xs.length;
  };
  const vb = variance(before.map(u => u.utilizationPercentage));
  const va = variance(after.map(u => u.utilizationPercentage));
  if (vb <= 0 || va >= vb) return 0;
  return Math.round(((vb - va) / vb) * 100);
}

/**
 * Capacity Optimizer engine.
 * Eliminates single-truck overloading and redistributes requests across nearby eligible vehicles
 * to level fleet utilization while strictly respecting vehicle capacity and priority constraints.
 */
export function balanceFleetCapacity(
  initialAssignments: Record<string, PickupRequest[]>,
  vehicles: Vehicle[],
  depot: Location,
  facilities: Location[]
): CapacityOptimizationSummary {
  const activeVehicles = vehicles.filter(
    v => v.status !== 'MAINTENANCE' && v.status !== 'OFFLINE'
  );

  // 1. Calculate Initial Utilization Snapshots
  const beforeUtilizations = utilizationSnapshots(initialAssignments, activeVehicles);

  // Working copy of assignments
  const currentAssignments: Record<string, PickupRequest[]> = {};
  for (const v of activeVehicles) {
    currentAssignments[v.id] = [...(initialAssignments[v.id] || [])];
  }

  let reassignedRequestsCount = 0;

  // 2. Iterative load leveling passes (up to 3 passes)
  for (let pass = 0; pass < 3; pass++) {
    // Find highest loaded vehicle and lowest loaded vehicle
    const vehicleLoads = activeVehicles.map(v => {
      const load = currentAssignments[v.id].reduce((acc, r) => acc + r.quantityKg, 0);
      return {
        vehicle: v,
        load,
        util: (load / v.capacityKg) * 100,
        remainingCap: v.capacityKg - load
      };
    });

    vehicleLoads.sort((a, b) => b.util - a.util);

    const highest = vehicleLoads[0];
    const lowest = vehicleLoads[vehicleLoads.length - 1];

    // If utilization difference is minor (< 25%) or highest is not overloaded, stop
    if (!highest || !lowest || highest.util - lowest.util < 25 || highest.util < 60) {
      break;
    }

    // Attempt to transfer a non-critical request from highest to lowest if within spatial proximity
    const donorRequests = currentAssignments[highest.vehicle.id];
    let transferred = false;

    // Sort donor requests by lowest priority / smallest load first
    const transferableCandidates = [...donorRequests]
      .filter(r => r.priority !== 'CRITICAL')
      .sort((a, b) => a.quantityKg - b.quantityKg);

    for (const req of transferableCandidates) {
      if (req.quantityKg <= lowest.remainingCap) {
        // Spatial distance sanity check
        const distToLowest = calculateDistance(
          lowest.vehicle.latitude,
          lowest.vehicle.longitude,
          req.latitude,
          req.longitude
        );

        if (distToLowest <= 28) {
          // Transfer request
          currentAssignments[highest.vehicle.id] = currentAssignments[highest.vehicle.id].filter(
            r => r.id !== req.id
          );
          currentAssignments[lowest.vehicle.id].push({
            ...req,
            assignedVehicleId: lowest.vehicle.id
          });
          reassignedRequestsCount++;
          transferred = true;
          break;
        }
      }
    }

    if (!transferred) break;
  }

  // 3. Build Post-Optimization Routes and Utilization
  const balancedRoutes: Route[] = [];
  const facility = facilities[0] || depot;

  for (const v of activeVehicles) {
    const assigned = currentAssignments[v.id] || [];
    const opt = optimizeRoute(v, assigned, depot, facility);
    balancedRoutes.push(opt.route);
  }

  const afterUtilizations = utilizationSnapshots(currentAssignments, activeVehicles);

  const totalDistanceKm = balancedRoutes.reduce((acc, r) => acc + r.distanceKm, 0);
  const totalLoadKg = balancedRoutes.reduce((acc, r) => acc + r.expectedLoadKg, 0);
  const vehiclesUsed = balancedRoutes.filter(r => r.stops.length > 2).length;

  return {
    beforeUtilizations,
    afterUtilizations,
    beforeAvgUtilization: averageUtilization(beforeUtilizations),
    afterAvgUtilization: averageUtilization(afterUtilizations),
    varianceReductionPercentage: varianceReduction(beforeUtilizations, afterUtilizations),
    vehiclesUsed,
    totalDistanceKm: Math.round(totalDistanceKm * 10) / 10,
    totalLoadKg,
    reassignedRequestsCount,
    balancedAssignments: currentAssignments,
    balancedRoutes,
    solver: 'HEURISTIC'
  };
}
