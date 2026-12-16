
import numpy as np


DEFAULT_COST_MATRIX = {
    "SHIP": {
        "SHIP": 0,
        "DOWNGRADE": 100,
        "REWORK": 500
    },
    "DOWNGRADE": {
        "SHIP": 300,
        "DOWNGRADE": 0,
        "REWORK": 200
    },
    "REWORK": {
        "SHIP": 1000,
        "DOWNGRADE": 400,
        "REWORK": 0
    }
}


def calculate_decision_cost(
    actual_decision,
    predicted_decision,
    cost_matrix=None
):
    """
    Calculate the cost of a grading decision.

    Rows represent actual decisions.
    Columns represent predicted decisions.

    Costs are illustrative and should be calibrated
    using real operational and financial data.
    """

    if cost_matrix is None:
        cost_matrix = DEFAULT_COST_MATRIX

    if actual_decision not in cost_matrix:
        raise ValueError("Unknown actual decision.")

    if predicted_decision not in cost_matrix[actual_decision]:
        raise ValueError("Unknown predicted decision.")

    return cost_matrix[actual_decision][predicted_decision]


def calculate_total_decision_cost(
    actual_decisions,
    predicted_decisions,
    cost_matrix=None
):
    """
    Calculate total and average decision cost.
    """

    if len(actual_decisions) != len(predicted_decisions):
        raise ValueError("Decision lists must have equal lengths.")

    costs = []

    for actual, predicted in zip(
        actual_decisions,
        predicted_decisions
    ):

        cost = calculate_decision_cost(
            actual,
            predicted,
            cost_matrix
        )

        costs.append(cost)

    return {
        "number_of_decisions": len(costs),
        "total_cost": float(np.sum(costs)),
        "average_cost": (
            float(np.mean(costs)) if costs else 0.0
        ),
        "individual_costs": costs
    }
