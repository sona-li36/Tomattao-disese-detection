import google.generativeai as gen_ai

# gen_ai.configure(api_key="AIzaSyBNDis68xkBc4cxrpsEVu-Wfv_dTQ2eDNg")
gen_ai.configure(api_key="AIzaSyCcXtV2jaL4DVoDGreVMZMkRdA0mPuf870")

models = gen_ai.list_models()
chat_model = gen_ai.GenerativeModel("gemini-2.5-flash")
for model in models:
    print(model.name)
