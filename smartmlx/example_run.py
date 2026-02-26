from smartmlx import SmartMLX

model = SmartMLX(
    data="data.csv",
    target="label"
)

model.fit()