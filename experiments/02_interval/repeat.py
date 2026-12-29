from run import ProcessPoolExecutor, evaluate, HERE, pd, product, json

if __name__=="__main__":
    profile = {}
    for dataset,steps,shifts in (("decisions",[900,300,150],range(20,31)),("bridge",[450],range(20,31)),("boundary",[900,450,300,150],[31])):
        df = pd.read_csv(HERE/(dataset+".csv"),float_precision="round_trip")
        with ProcessPoolExecutor(max_workers=2) as pool:
            rerun = pd.DataFrame([row for batch in pool.map(evaluate,product(steps,shifts,(41,73))) for row in batch])
        pd.testing.assert_frame_equal(df,rerun,check_exact=True)
        print(dataset,len(df),"identical",flush=True)
        profile[dataset]=dict(rows=len(df),columns=len(df.columns),exact_match=True)
    (HERE/"repeat_qa.json").write_text(json.dumps(profile,indent=2)+"\n",encoding="utf-8")
