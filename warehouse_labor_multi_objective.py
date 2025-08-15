import pulp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def optimize_warehouse_labor_multi_objective(weight_cost=0.5, weight_productivity=0.3, weight_overtime=0.2):
    """
    Multi-objective Mixed Integer Linear Programming model for warehouse labor optimization.
    
    Objectives:
    1. Minimize total labor cost
    2. Maximize productivity
    3. Minimize overtime costs
    
    Args:
        weight_cost: Weight for cost minimization objective (0-1)
        weight_productivity: Weight for productivity maximization objective (0-1)
        weight_overtime: Weight for overtime minimization objective (0-1)
        
    Note: Weights should sum to 1.0
    """
    if abs((weight_cost + weight_productivity + weight_overtime) - 1.0) > 0.001:
        raise ValueError("Weights must sum to 1.0")
    
    # ====== SAMPLE DATA ======
    
    # Define shifts
    shifts = ['Morning', 'Afternoon', 'Night']
    
    # Define skillsets
    skillsets = ['Picker', 'Packer', 'Forklift', 'Supervisor', 'Loader']
    
    # Fixed number of permanent employees per skillset
    permanent_employees = {
        'Picker': 15,
        'Packer': 12,
        'Forklift': 8,
        'Supervisor': 4,
        'Loader': 10
    }
    
    # Cost parameters
    hourly_cost = {
        # Regular hourly cost for permanent employees
        ('Permanent', 'Picker'): 15,
        ('Permanent', 'Packer'): 16,
        ('Permanent', 'Forklift'): 22,
        ('Permanent', 'Supervisor'): 28,
        ('Permanent', 'Loader'): 18,
        # Higher costs for external hires
        ('External', 'Picker'): 22,
        ('External', 'Packer'): 24,
        ('External', 'Forklift'): 32,
        ('External', 'Supervisor'): 40,
        ('External', 'Loader'): 26
    }
    
    # Shift premiums (multipliers applied to base hourly cost)
    shift_premium = {
        'Morning': 1.0,    # No premium
        'Afternoon': 1.1,  # 10% premium
        'Night': 1.25      # 25% premium
    }
    
    # Overtime premiums (applied when workers exceed regular hours)
    overtime_premium = 1.5  # 50% premium for overtime hours
    
    # Hours per shift
    hours_per_shift = 8
    
    # Maximum regular hours per employee per week (to track overtime)
    max_regular_hours_per_week = 40
    
    # Productivity rates per skillset (units processed per hour)
    productivity_rate = {
        ('Permanent', 'Picker'): 25,  # Permanent employees are more productive
        ('Permanent', 'Packer'): 30,
        ('Permanent', 'Forklift'): 15,
        ('Permanent', 'Supervisor'): 0,  # Supervisors don't directly contribute to units processed
        ('Permanent', 'Loader'): 40,
        ('External', 'Picker'): 18,  # External hires are less productive
        ('External', 'Packer'): 22,
        ('External', 'Forklift'): 12,
        ('External', 'Supervisor'): 0,
        ('External', 'Loader'): 32
    }
    
    # Workload demand (in units to be processed) for each shift
    demand = {
        'Morning': 12000,
        'Afternoon': 10000,
        'Night': 6000
    }
    
    # Minimum workload requirements (in labor-hours) for each skillset and shift
    min_workload = {
        ('Picker', 'Morning'): 80,
        ('Picker', 'Afternoon'): 64,
        ('Picker', 'Night'): 40,
        ('Packer', 'Morning'): 64,
        ('Packer', 'Afternoon'): 56,
        ('Packer', 'Night'): 32,
        ('Forklift', 'Morning'): 32,
        ('Forklift', 'Afternoon'): 24,
        ('Forklift', 'Night'): 16,
        ('Supervisor', 'Morning'): 16,
        ('Supervisor', 'Afternoon'): 16,
        ('Supervisor', 'Night'): 8,
        ('Loader', 'Morning'): 48,
        ('Loader', 'Afternoon'): 40,
        ('Loader', 'Night'): 24
    }
    
    # Maximum number of external hires per skillset (resource constraint)
    max_external_hires = {
        'Picker': 20,
        'Packer': 15,
        'Forklift': 10,
        'Supervisor': 3,
        'Loader': 12
    }
    
    # ====== MODEL SETUP ======
    
    # Create the model
    model = pulp.LpProblem("Multi_Objective_Warehouse_Optimization", pulp.LpMinimize)
    
    # Decision Variables
    
    # 1. Regular hours worked by permanent employees
    regular_hours_permanent = {}
    for skillset in skillsets:
        for shift in shifts:
            regular_hours_permanent[(skillset, shift)] = pulp.LpVariable(
                f"reg_hours_perm_{skillset}_{shift}", 
                lowBound=0, 
                cat='Continuous'
            )
    
    # 2. Overtime hours worked by permanent employees
    overtime_hours_permanent = {}
    for skillset in skillsets:
        for shift in shifts:
            overtime_hours_permanent[(skillset, shift)] = pulp.LpVariable(
                f"ot_hours_perm_{skillset}_{shift}", 
                lowBound=0, 
                cat='Continuous'
            )
    
    # 3. Hours worked by external hires (no overtime for external hires in this model)
    hours_external = {}
    for skillset in skillsets:
        for shift in shifts:
            hours_external[(skillset, shift)] = pulp.LpVariable(
                f"hours_ext_{skillset}_{shift}", 
                lowBound=0, 
                cat='Continuous'
            )
    
    # 4. Number of external hires
    external_hires = {}
    for skillset in skillsets:
        external_hires[skillset] = pulp.LpVariable(
            f"ext_hires_{skillset}", 
            lowBound=0, 
            cat='Integer'
        )
    
    # ====== OBJECTIVE FUNCTIONS ======
    
    # 1. Total Labor Cost (to minimize)
    total_cost = pulp.lpSum(
        # Cost of regular hours for permanent employees
        regular_hours_permanent[(skillset, shift)] * 
        hourly_cost[('Permanent', skillset)] * 
        shift_premium[shift]
        for skillset in skillsets
        for shift in shifts
    ) + pulp.lpSum(
        # Cost of overtime hours for permanent employees
        overtime_hours_permanent[(skillset, shift)] * 
        hourly_cost[('Permanent', skillset)] * 
        shift_premium[shift] * 
        overtime_premium
        for skillset in skillsets
        for shift in shifts
    ) + pulp.lpSum(
        # Cost of external hires
        hours_external[(skillset, shift)] * 
        hourly_cost[('External', skillset)] * 
        shift_premium[shift]
        for skillset in skillsets
        for shift in shifts
    )
    
    # 2. Productivity (to maximize, so we negate it for minimization problem)
    total_productivity = pulp.lpSum(
        # Productivity from permanent employees
        (regular_hours_permanent[(skillset, shift)] + overtime_hours_permanent[(skillset, shift)]) * 
        productivity_rate[('Permanent', skillset)]
        for skillset in skillsets
        for shift in shifts
    ) + pulp.lpSum(
        # Productivity from external hires
        hours_external[(skillset, shift)] * 
        productivity_rate[('External', skillset)]
        for skillset in skillsets
        for shift in shifts
    )
    
    # 3. Overtime cost (to minimize)
    overtime_cost = pulp.lpSum(
        overtime_hours_permanent[(skillset, shift)] * 
        hourly_cost[('Permanent', skillset)] * 
        shift_premium[shift] * 
        overtime_premium
        for skillset in skillsets
        for shift in shifts
    )
    
    # Normalize the objectives for proper weighting
    # We'll use estimated maximum values based on the problem context
    max_cost_estimate = 50000  # Estimated max possible cost
    max_productivity_estimate = 30000  # Estimated max possible productivity
    max_overtime_cost_estimate = 15000  # Estimated max overtime cost
    
    normalized_cost = total_cost / max_cost_estimate
    normalized_productivity = total_productivity / max_productivity_estimate
    normalized_overtime = overtime_cost / max_overtime_cost_estimate
    
    # Combined multi-objective function with weights
    model += (
        weight_cost * normalized_cost - 
        weight_productivity * normalized_productivity + 
        weight_overtime * normalized_overtime
    )
    
    # ====== CONSTRAINTS ======
    
    # Constraint 1: Meet minimum workload requirements
    for skillset in skillsets:
        for shift in shifts:
            model += (
                regular_hours_permanent[(skillset, shift)] + 
                overtime_hours_permanent[(skillset, shift)] + 
                hours_external[(skillset, shift)] >= min_workload[(skillset, shift)],
                f"Min_Workload_{skillset}_{shift}"
            )
    
    # Constraint 2: Total available permanent employees per skillset
    for skillset in skillsets:
        available_hours_per_week = permanent_employees[skillset] * max_regular_hours_per_week
        model += (
            pulp.lpSum(regular_hours_permanent[(skillset, shift)] for shift in shifts) <= available_hours_per_week,
            f"Available_Regular_Hours_{skillset}"
        )
    
    # Constraint 3: Maximum number of external hires
    for skillset in skillsets:
        model += (
            external_hires[skillset] <= max_external_hires[skillset],
            f"Max_External_Hires_{skillset}"
        )
    
    # Constraint 4: External hours are limited by number of external hires
    for skillset in skillsets:
        for shift in shifts:
            model += (
                hours_external[(skillset, shift)] <= external_hires[skillset] * hours_per_shift,
                f"External_Hours_Limit_{skillset}_{shift}"
            )
    
    # Constraint 5: Total productivity must meet demand for each shift
    for shift in shifts:
        model += (
            pulp.lpSum(
                (regular_hours_permanent[(skillset, shift)] + overtime_hours_permanent[(skillset, shift)]) * 
                productivity_rate[('Permanent', skillset)]
                for skillset in skillsets
            ) + 
            pulp.lpSum(
                hours_external[(skillset, shift)] * productivity_rate[('External', skillset)]
                for skillset in skillsets
            ) >= demand[shift],
            f"Meet_Demand_{shift}"
        )
    
    # Constraint 6: Minimum supervisor ratio per shift (combining both permanent and external)
    for shift in shifts:
        model += (
            (regular_hours_permanent[('Supervisor', shift)] + 
             overtime_hours_permanent[('Supervisor', shift)] + 
             hours_external[('Supervisor', shift)]) >= 
            0.1 * pulp.lpSum(
                regular_hours_permanent[(skillset, shift)] + 
                overtime_hours_permanent[(skillset, shift)] + 
                hours_external[(skillset, shift)]
                for skillset in skillsets if skillset != 'Supervisor'
            ),
            f"Min_Supervisor_Ratio_{shift}"
        )
    
    # Constraint 7: Forklift operators required based on Pickers (1 forklift per 5 pickers)
    for shift in shifts:
        model += (
            (regular_hours_permanent[('Forklift', shift)] + 
             overtime_hours_permanent[('Forklift', shift)] + 
             hours_external[('Forklift', shift)]) >= 
            0.2 * (regular_hours_permanent[('Picker', shift)] + 
                   overtime_hours_permanent[('Picker', shift)] + 
                   hours_external[('Picker', shift)]),
            f"Forklift_Requirement_{shift}"
        )
    
    # ====== SOLVE THE MODEL ======
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    
    # ====== RESULTS ======
    print(f"Status: {pulp.LpStatus[model.status]}")
    
    if model.status != pulp.LpStatusOptimal:
        print("Model did not find an optimal solution.")
        return None
    
    # Calculate the actual values of each objective
    actual_cost = pulp.value(total_cost)
    actual_productivity = pulp.value(total_productivity)
    actual_overtime_cost = pulp.value(overtime_cost)
    
    print(f"Total Labor Cost: ${actual_cost:.2f}")
    print(f"Total Productivity (units): {actual_productivity:.0f}")
    print(f"Total Overtime Cost: ${actual_overtime_cost:.2f}")
    
    # Prepare results
    results = []
    
    # Process permanent employee results
    for skillset in skillsets:
        for shift in shifts:
            reg_hours = pulp.value(regular_hours_permanent[(skillset, shift)])
            ot_hours = pulp.value(overtime_hours_permanent[(skillset, shift)])
            
            if reg_hours > 0 or ot_hours > 0:
                reg_cost = reg_hours * hourly_cost[('Permanent', skillset)] * shift_premium[shift]
                ot_cost = ot_hours * hourly_cost[('Permanent', skillset)] * shift_premium[shift] * overtime_premium
                productivity = (reg_hours + ot_hours) * productivity_rate[('Permanent', skillset)]
                
                results.append({
                    'Skillset': skillset,
                    'Shift': shift,
                    'Worker Type': 'Permanent',
                    'Regular Hours': reg_hours,
                    'Overtime Hours': ot_hours,
                    'Total Hours': reg_hours + ot_hours,
                    'Regular Cost': reg_cost,
                    'Overtime Cost': ot_cost,
                    'Total Cost': reg_cost + ot_cost,
                    'Productivity': productivity
                })
    
    # Process external hire results
    for skillset in skillsets:
        ext_hired = pulp.value(external_hires[skillset])
        
        for shift in shifts:
            ext_hours = pulp.value(hours_external[(skillset, shift)])
            
            if ext_hours > 0:
                ext_cost = ext_hours * hourly_cost[('External', skillset)] * shift_premium[shift]
                productivity = ext_hours * productivity_rate[('External', skillset)]
                
                results.append({
                    'Skillset': skillset,
                    'Shift': shift,
                    'Worker Type': 'External',
                    'Regular Hours': ext_hours,
                    'Overtime Hours': 0,
                    'Total Hours': ext_hours,
                    'Regular Cost': ext_cost,
                    'Overtime Cost': 0,
                    'Total Cost': ext_cost,
                    'Productivity': productivity
                })
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate headcount from hours
    results_df['Headcount'] = (results_df['Total Hours'] / hours_per_shift).round(1)
    
    # Summary of external hires
    external_summary = {}
    for skillset in skillsets:
        external_summary[skillset] = pulp.value(external_hires[skillset])
    
    print("\nOptimal Solution Summary:")
    print(results_df[['Skillset', 'Shift', 'Worker Type', 'Headcount', 'Regular Hours', 
                      'Overtime Hours', 'Total Cost', 'Productivity']])
    
    print("\nExternal Hires Required:")
    for skillset, count in external_summary.items():
        print(f"{skillset}: {int(count)}")
    
    # Calculate totals by skillset
    skillset_summary = results_df.groupby('Skillset').agg({
        'Headcount': 'sum',
        'Regular Hours': 'sum',
        'Overtime Hours': 'sum',
        'Total Cost': 'sum',
        'Productivity': 'sum'
    }).reset_index()
    
    print("\nSummary by Skillset:")
    print(skillset_summary)
    
    # Calculate totals by shift
    shift_summary = results_df.groupby('Shift').agg({
        'Headcount': 'sum',
        'Regular Hours': 'sum',
        'Overtime Hours': 'sum',
        'Total Cost': 'sum',
        'Productivity': 'sum'
    }).reset_index()
    
    print("\nSummary by Shift:")
    print(shift_summary)
    
    # Calculate totals by worker type
    type_summary = results_df.groupby('Worker Type').agg({
        'Headcount': 'sum',
        'Regular Hours': 'sum',
        'Overtime Hours': 'sum',
        'Total Cost': 'sum',
        'Productivity': 'sum'
    }).reset_index()
    
    print("\nSummary by Worker Type:")
    print(type_summary)
    
    # ====== VISUALIZATION ======
    
    # Set up the figure with a grid
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 2, figure=fig)
    
    # Plot 1: Headcount by skillset and worker type
    ax1 = fig.add_subplot(gs[0, 0])
    pivot_data = results_df.pivot_table(
        index='Skillset', 
        columns='Worker Type', 
        values='Headcount', 
        aggfunc='sum'
    ).fillna(0)
    pivot_data.plot(kind='bar', ax=ax1, stacked=True)
    ax1.set_title('Headcount by Skillset and Worker Type')
    ax1.set_ylabel('Number of Workers')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Plot 2: Costs by shift
    ax2 = fig.add_subplot(gs[0, 1])
    cost_data = results_df.pivot_table(
        index='Shift', 
        values=['Regular Cost', 'Overtime Cost'], 
        aggfunc='sum'
    )
    cost_data.plot(kind='bar', ax=ax2, stacked=True)
    ax2.set_title('Costs by Shift')
    ax2.set_ylabel('Cost ($)')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Plot 3: Hours by worker type and shift
    ax3 = fig.add_subplot(gs[1, 0])
    hours_data = results_df.pivot_table(
        index='Shift', 
        columns='Worker Type', 
        values='Total Hours', 
        aggfunc='sum'
    ).fillna(0)
    hours_data.plot(kind='bar', ax=ax3, stacked=True)
    ax3.set_title('Hours by Worker Type and Shift')
    ax3.set_ylabel('Hours')
    ax3.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Plot 4: Productivity by shift
    ax4 = fig.add_subplot(gs[1, 1])
    productivity_data = results_df.pivot_table(
        index='Shift', 
        columns='Worker Type', 
        values='Productivity', 
        aggfunc='sum'
    ).fillna(0)
    productivity_data.plot(kind='bar', ax=ax4, stacked=True)
    ax4.set_title('Productivity by Shift and Worker Type')
    ax4.set_ylabel('Units Processed')
    ax4.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # Return results for further analysis
    return {
        'model': model,
        'results_df': results_df,
        'total_cost': actual_cost,
        'total_productivity': actual_productivity,
        'overtime_cost': actual_overtime_cost,
        'permanent_employees': permanent_employees,
        'external_hires': external_summary
    }

# Example usage with different objective weights
if __name__ == "__main__":
    # Balanced objectives
    print("SCENARIO 1: BALANCED OBJECTIVES")
    results1 = optimize_warehouse_labor_multi_objective(
        weight_cost=0.5, 
        weight_productivity=0.3, 
        weight_overtime=0.2
    )
    print("\n" + "="*80 + "\n")
    
    # Cost-focused
    print("SCENARIO 2: COST-FOCUSED")
    results2 = optimize_warehouse_labor_multi_objective(
        weight_cost=0.7, 
        weight_productivity=0.2, 
        weight_overtime=0.1
    )
    print("\n" + "="*80 + "\n")
    
    # Productivity-focused
    print("SCENARIO 3: PRODUCTIVITY-FOCUSED")
    results3 = optimize_warehouse_labor_multi_objective(
        weight_cost=0.3, 
        weight_productivity=0.6, 
        weight_overtime=0.1
    )
