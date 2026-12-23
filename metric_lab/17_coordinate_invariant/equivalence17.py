"""Concrete orthogonal reparameterization limit in a standalone exact example."""
from scipy.special import expit
from common17 import OUT, csv_save, json_save, np, summarize_archive


def matrix(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def main():
    root = OUT / "CI_F"
    root.mkdir(exist_ok=False, parents=True)
    n = 4096
    theta = 2 * np.pi * np.arange(n) / n
    z = np.sqrt(2) * np.column_stack((np.cos(theta), np.sin(theta)))
    angle = np.pi / 4
    q = matrix(angle)
    alternative = z @ q.T
    x = np.array([[.3,-.8],[-.7,.2],[1.1,.4]])
    orig = expit(z @ x.T)
    repl = expit(alternative @ (x @ q.T).T)
    probability_delta = float(np.abs(orig-repl).max())
    if probability_delta > 1e-14:
        raise ValueError("Observation probabilities are not identical")
    r = np.linspace(0,np.pi/2,n+1)
    rows = []
    for leak in (.2,.3):
        cap = min(np.arcsin(leak), np.arccos(.95))
        distances = [np.abs(((r - a + np.pi/4.) % (np.pi/2.)) - np.pi/4.) for a in (0,angle)]
        gates = [(np.sin(d)<leak)&(np.cos(d)>=.95) for d in distances]
        if (gates[0]&gates[1]).any() or 2*cap >= angle:
            raise ValueError("Historical-type gates overlap in the example")
        rows.append(dict(leak_threshold=leak,min_mcc=.95,individual_radius_degrees=float(np.rad2deg(cap)),
                         separation_degrees=45,grid_size=len(r),grid_overlap=int((gates[0]&gates[1]).sum()),
                         original_passing=int(gates[0].sum()),alternative_passing=int(gates[1].sum()),
                         max_observation_probability_error=probability_delta))
    csv_save(root/"angular_feasibility.csv",rows)
    json_save(root/"manifest.json",dict(kind="exact_standalone_control", q=q.tolist(), stimuli=x.tolist(),
                                       assumption="the model family allows the corresponding inverse coordinate chart"))
    summarize_archive(root.name, [p for p in root.iterdir() if p.is_file()], [root/"angular_feasibility.csv"])


if __name__ == "__main__":
    main()
