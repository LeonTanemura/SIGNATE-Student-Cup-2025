import google.generativeai as genai

# あなたのAPIキーを設定
MY_API_KEY = "AIzaSyCPgBu5Pob1IcCqCw2MouwTHOBcOXH-CN8"

def list_and_test_models():
    print("--- 利用可能なモデルのリストを取得中 ---")
    
    try:
        genai.configure(api_key=MY_API_KEY)
        
        # 利用可能なすべてのモデルをループで確認
        available_model_names = []
        for m in genai.list_models():
            # 'generateContent'（テキスト生成）に対応しているモデルのみを表示
            if 'generateContent' in m.supported_generation_methods:
                print(f"Model ID: {m.name}")
                print(f"  Display Name: {m.display_name}")
                print(f"  Supported Methods: {m.supported_generation_methods}")
                print("-" * 30)
                available_model_names.append(m.name)
        
        if not available_model_names:
            print("利用可能なモデルが見つかりませんでした。APIキーを確認してください。")
            return

        # リストの最初にあるモデルで実際に通信テスト
        selected_model = available_model_names[0]
        print(f"\n[テスト実行] モデル '{selected_model}' でテスト送信します...")
        
        model = genai.GenerativeModel(model_name=selected_model)
        response = model.generate_content("hello")
        
        print(f"応答成功: {response.text}")
        print(f"\n[結論] あなたの環境では '{selected_model}' が確実に動作します。")

    except Exception as e:
        print(f"\n[エラー] 確認中に問題が発生しました: {e}")

if __name__ == "__main__":
    list_and_test_models()