# Copyright (c) 2013: Iain Dunning, Miles Lubin, and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestCustomBackend

using Test
import Ipopt
import MathOptInterface as MOI

# The backend stores two solver rows for one vector constraint.
struct PairOfRows <: MOI.AbstractVectorFunction
    x::MOI.VariableIndex
end

const CI = MOI.ConstraintIndex{PairOfRows,MOI.Nonnegatives}

function MOI.supports_constraint(
    ::MOI.Nonlinear.Model,
    ::Type{PairOfRows},
    ::Type{MOI.Nonnegatives},
)
    return true
end

function MOI.add_constraint(
    m::MOI.Nonlinear.Model,
    f::PairOfRows,
    ::MOI.Nonnegatives,
)
    a = MOI.ScalarNonlinearFunction(:-, Any[f.x, 1.0])
    c = MOI.add_constraint(m, a, MOI.GreaterThan(0.0))
    b = MOI.ScalarNonlinearFunction(:+, Any[f.x, 2.0])
    MOI.add_constraint(m, b, MOI.GreaterThan(0.0))
    return CI(c.value)
end

function MOI.is_valid(m::MOI.Nonlinear.Model, ci::CI)
    return MOI.is_valid(m, MOI.Nonlinear.ConstraintIndex(ci.value))
end

function MOI.Utilities.rows(::MOI.Nonlinear.Model, ci::CI)
    return ci.value:(ci.value+1)
end

@testset "Results for backend-defined rows" begin
    m = Ipopt.Optimizer()
    MOI.set(m, MOI.Silent(), true)
    x = MOI.add_variable(m)
    @test MOI.supports_constraint(m, PairOfRows, MOI.Nonnegatives)
    c = MOI.add_constraint(m, PairOfRows(x), MOI.Nonnegatives(2))
    block =
        MOI.NLPBlockData([], MOI.Test.FeasibilitySenseEvaluator(false), true)
    @test_throws ErrorException MOI.set(m, MOI.NLPBlock(), block)
    _, cp = MOI.add_constrained_variable(m, MOI.Parameter(7.0))
    MOI.set(m, MOI.ObjectiveFunction{MOI.VariableIndex}(), x)
    MOI.set(m, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.optimize!(m)
    @test MOI.get(m, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
    @test MOI.get(m, MOI.ConstraintPrimal(), c) ≈ [0, 3] atol = 1e-6
    @test MOI.get(m, MOI.ConstraintPrimal(), cp) == 7.0
    @test MOI.get(m, MOI.ConstraintDual(), c) ≈ [1, 0] atol = 1e-6
end

end
