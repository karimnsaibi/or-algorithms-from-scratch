"""Interactive demo: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from or_algorithms import decision_criteria, format_tableau, hungarian, solve_lp

st.set_page_config(page_title='OR from scratch', layout='wide')
st.title('Operations research, solved from scratch')
st.caption('Every solver here is written in plain Python/NumPy and tested against SciPy.')
lp_tab, assign_tab, decide_tab = st.tabs(['Linear programming', 'Assignment', 'Decisions under uncertainty'])


def feasible_region(A, b, senses, x_opt, names):
    """Shade the feasible region of a two-variable problem."""
    limits = [b[i] / A[i, j] for i in range(len(b)) for j in range(2) if A[i, j] > 0 and b[i] > 0]
    top = 1.15 * max([*limits, *x_opt, 1])
    grid = np.linspace(0, top, 400)
    X, Y = np.meshgrid(grid, grid)
    ok = np.ones_like(X, dtype=bool)
    for (a1, a2), rhs, sense in zip(A, b, senses):
        lhs = a1 * X + a2 * Y
        tol = (abs(a1) + abs(a2)) * top / 400
        ok &= lhs <= rhs + 1e-9 if sense == '<=' else lhs >= rhs - 1e-9 if sense == '>=' else abs(lhs - rhs) <= tol
    fig = go.Figure(go.Heatmap(x=grid, y=grid, z=ok.astype(int), showscale=False, hoverinfo='skip',
                               colorscale=[[0, 'rgba(0,0,0,0)'], [1, 'rgba(46,134,193,0.35)']], zmin=0, zmax=1))
    for i, ((a1, a2), rhs) in enumerate(zip(A, b)):
        if a2 != 0:
            fig.add_scatter(x=grid, y=(rhs - a1 * grid) / a2, mode='lines', name=f'constraint {i + 1}')
        elif a1 != 0:
            fig.add_scatter(x=[rhs / a1] * 2, y=[0, top], mode='lines', name=f'constraint {i + 1}')
    fig.add_scatter(x=[x_opt[0]], y=[x_opt[1]], mode='markers', name='optimum', marker=dict(size=14, symbol='star'))
    fig.update_layout(xaxis_title=names[0], yaxis_title=names[1], xaxis_range=[0, top], yaxis_range=[0, top],
                      height=480, margin=dict(l=0, r=0, t=10, b=0))
    return fig


with lp_tab:
    st.write('Default case: a furniture maker choosing how many desks and chairs to build.')
    goal = st.radio('Goal', ['Maximize', 'Minimize'], horizontal=True)
    st.write('Objective coefficients')
    n = st.number_input('Number of variables', 1, 8, 2)
    names = [f'x{j + 1}' for j in range(n)]
    default_c = [70.0, 50.0] if n == 2 else [1.0] * n
    c = st.data_editor(pd.DataFrame([default_c], columns=names), hide_index=True, key=f'c{n}')
    base = ([[4, 3, '<=', 240], [2, 1, '<=', 100], [1, 1, '<=', 60]] if n == 2
            else [[1] * n + ['<=', 10]])
    st.write('Constraints (rows can be added or removed)')
    table = st.data_editor(
        pd.DataFrame(base, columns=[*names, 'sense', 'rhs']), num_rows='dynamic', hide_index=True, key=f'A{n}',
        column_config={'sense': st.column_config.SelectboxColumn(options=['<=', '>=', '='], required=True)})
    table = table.dropna()
    if table.empty or c.isna().any().any():
        st.info('Fill in the objective and at least one complete constraint.')
    else:
        A, b = table[names].to_numpy(float), table['rhs'].to_numpy(float)
        senses = list(table['sense'])
        r = solve_lp(c.to_numpy(float)[0], A, b, senses, maximize=goal == 'Maximize', trace=True)
        if r.status != 'optimal':
            st.error(f'This problem is {r.status}.')
        else:
            st.metric('Optimal objective', f'{r.objective:,.2f}')
            left, right = st.columns(2)
            left.dataframe(pd.DataFrame({'variable': names, 'value': r.x, 'reduced cost': r.reduced_costs,
                                         'coefficient from': r.c_ranges[:, 0], 'to': r.c_ranges[:, 1]}),
                           hide_index=True)
            rows = {'constraint': range(1, len(b) + 1), 'slack': r.slacks, 'shadow price': r.shadow_prices}
            if r.b_ranges is not None:
                rows |= {'rhs from': r.b_ranges[:, 0], 'to': r.b_ranges[:, 1]}
            right.dataframe(pd.DataFrame(rows), hide_index=True)
            if n == 2:
                st.plotly_chart(feasible_region(A, b, senses, r.x, names))
            with st.expander(f'Simplex tableaus ({r.iterations} pivots)'):
                st.caption('s = slack, e = surplus, a = artificial; the number is the constraint.')
                two_phase = r.history[0]['phase'] == 1
                for step, snap in enumerate(r.history):
                    width = snap['tableau'].shape[1] - 1
                    phase = ' (phase I: find a feasible point)' if snap['phase'] == 1 else ' (phase II: optimize)'
                    st.text(f'Step {step}{phase if two_phase else ""}')
                    st.text(format_tableau(snap, r.column_names[:width]))

with assign_tab:
    st.write('Give each worker (row) one job (column) at the lowest total cost, or the highest total value.')
    costs = st.data_editor(pd.DataFrame([[150, 200, 125], [280, 150, 180], [300, 220, 340]],
                                        index=['Technician A', 'Technician B', 'Technician C'],
                                        columns=['Job 1', 'Job 2', 'Job 3']))
    best_is_max = st.checkbox('Maximize instead')
    if costs.isna().any().any():
        st.info('Fill every cell.')
    else:
        rows_, cols_, total = hungarian(costs.to_numpy(float), maximize=best_is_max)
        st.metric('Total', f'{total:,.2f}')
        st.dataframe(pd.DataFrame({'worker': costs.index[rows_], 'job': costs.columns[cols_],
                                   'value': costs.to_numpy()[rows_, cols_]}), hide_index=True)

with decide_tab:
    st.write('Rows are decisions, columns are what might happen, values are profits.')
    payoffs = st.data_editor(pd.DataFrame(
        [[225000, 150000, 75000], [195000, 195000, 120000], [145000, 145000, 145000]],
        index=['Produce 1 week', 'Produce 2 weeks', 'Produce 3 weeks'],
        columns=['No strike', '1-week strike', '2-week strike']))
    alpha = st.slider('Optimism (Hurwicz alpha)', 0.0, 1.0, 0.5)
    probs = st.data_editor(pd.DataFrame([[0.2, 0.4, 0.4]], columns=payoffs.columns), hide_index=True)
    p = probs.to_numpy(float)[0]
    if payoffs.isna().any().any() or probs.isna().any().any():
        st.info('Fill every cell.')
    elif np.any(p < 0) or abs(p.sum() - 1) > 1e-9:
        st.warning('Probabilities must be positive and add up to 1.')
    else:
        st.dataframe(decision_criteria.summary(payoffs.astype(float), p, alpha))
        info = decision_criteria.evpi(payoffs.astype(float), p)
        st.metric('Value of perfect information', f"{info['evpi']:,.2f}")
