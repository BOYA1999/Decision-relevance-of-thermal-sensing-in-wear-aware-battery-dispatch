from run import ProcessPoolExecutor, evaluate, product, HERE, pd

if __name__=="__main__":
    jobs = list(product([900,450,300,150],[31],(41,73)))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for batch in pool.map(evaluate,jobs) for row in batch]
    pd.DataFrame(rows).to_csv(HERE/"boundary.csv",index=False)
