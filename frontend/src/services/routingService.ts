import type { Route } from '../types/route';
import type { PickupRequest } from '../types/request';
import type { Vehicle } from '../types/vehicle';
import type { Location } from '../types/location';
import { assignRequestsToVehicles } from '../engines/vehicleAssignment';
import type { AssignmentWeights } from '../engines/vehicleAssignment';
import { optimizeRoute } from '../engines/routeOptimizer';
import {
  averageUtilization,
  balanceFleetCapacity,
  utilizationSnapshots,
  varianceReduction
} from '../engines/capacityOptimizer';
import type { CapacityOptimizationSummary } from '../engines/capacityOptimizer';
import { INITIAL_SEEDED_ROUTES } from '../data/routes';
import { mlService } from './mlService';

export interface FleetOptimizationPlan {
  routes: Route[];
  assignments: Record<string, PickupRequest[]>;
  unassignedRequests: PickupRequest[];
  capacitySummary: CapacityOptimizationSummary;
  timestamp: string;
}

const isActive = (v: Vehicle) => v.status !== 'MAINTENANCE' && v.status !== 'OFFLINE';

class RoutingService {
  private routes: Route[] = [...INITIAL_SEEDED_ROUTES];

  public async getRoutes(): Promise<Route[]> {
    return Promise.resolve([...this.routes]);
  }

  public async setRoutes(newRoutes: Route[]): Promise<Route[]> {
    this.routes = [...newRoutes];
    return Promise.resolve([...this.routes]);
  }

  /**
   * End-to-end Fleet Optimization Pipeline.
   *
   * Primary: OR-Tools capacitated multi-vehicle routing (ML service, /ml/route-optimize)
   * decides which truck serves which request and in what order.
   * Fallback (ML service unreachable): local multi-factor assignment -> greedy routing ->
   * capacity balancing.
   */
  public async optimizeFleet(
    requests: PickupRequest[],
    vehicles: Vehicle[],
    depot: Location,
    facilities: Location[],
    weights?: AssignmentWeights
  ): Promise<FleetOptimizationPlan> {
    // Local heuristic assignment: the fallback plan, and the "before" baseline for OR-Tools.
    const assignmentResult = assignRequestsToVehicles(requests, vehicles, weights);

    const orTools = await this.optimizeWithOrTools(
      requests, vehicles, depot, facilities, assignmentResult.vehicleAssignments
    );
    if (orTools) {
      this.routes = orTools.routes;
      return orTools;
    }

    const capacitySummary = balanceFleetCapacity(
      assignmentResult.vehicleAssignments,
      vehicles,
      depot,
      facilities
    );

    this.routes = capacitySummary.balancedRoutes;

    return {
      routes: capacitySummary.balancedRoutes,
      assignments: capacitySummary.balancedAssignments,
      unassignedRequests: assignmentResult.unassignedRequests,
      capacitySummary,
      timestamp: new Date().toLocaleTimeString()
    };
  }

  private async optimizeWithOrTools(
    requests: PickupRequest[],
    vehicles: Vehicle[],
    depot: Location,
    facilities: Location[],
    heuristicAssignments: Record<string, PickupRequest[]>
  ): Promise<FleetOptimizationPlan | null> {
    const activeVehicles = vehicles.filter(isActive);
    const plan = await mlService.optimizeRoutes(requests, activeVehicles, depot);
    if (!plan) return null;

    const byId = new Map(requests.map(r => [r.id, r]));
    const facility = facilities[0] || depot;
    const assignments: Record<string, PickupRequest[]> = {};
    const routes: Route[] = [];

    for (const v of activeVehicles) {
      const ordered = (plan.orderedStops[v.id] || [])
        .map(id => byId.get(id))
        .filter((r): r is PickupRequest => r !== undefined)
        .map(r => ({ ...r, assignedVehicleId: v.id }));
      assignments[v.id] = ordered;
      routes.push(optimizeRoute(v, ordered, depot, facility, { preserveOrder: true }).route);
    }

    const before = utilizationSnapshots(heuristicAssignments, activeVehicles);
    const after = utilizationSnapshots(assignments, activeVehicles);

    const heuristicVehicleOf = new Map<string, string>();
    for (const [vId, list] of Object.entries(heuristicAssignments)) {
      list.forEach(r => heuristicVehicleOf.set(r.id, vId));
    }
    const reassigned = Object.entries(assignments).reduce(
      (acc, [vId, list]) => acc + list.filter(r => heuristicVehicleOf.get(r.id) !== vId).length,
      0
    );

    const dropped = new Set(plan.droppedRequestIds);
    const totalDistanceKm = routes.reduce((acc, r) => acc + r.distanceKm, 0);

    const capacitySummary: CapacityOptimizationSummary = {
      beforeUtilizations: before,
      afterUtilizations: after,
      beforeAvgUtilization: averageUtilization(before),
      afterAvgUtilization: averageUtilization(after),
      varianceReductionPercentage: varianceReduction(before, after),
      vehiclesUsed: routes.filter(r => r.stops.length > 2).length,
      totalDistanceKm: Math.round(totalDistanceKm * 10) / 10,
      totalLoadKg: routes.reduce((acc, r) => acc + r.expectedLoadKg, 0),
      reassignedRequestsCount: reassigned,
      balancedAssignments: assignments,
      balancedRoutes: routes,
      solver: 'ORTOOLS'
    };

    return {
      routes,
      assignments,
      unassignedRequests: requests.filter(r => dropped.has(r.id)),
      capacitySummary,
      timestamp: new Date().toLocaleTimeString()
    };
  }
}

export const routingService = new RoutingService();
