import exercises as ex

def menu():
    functions = {name: obj for name, obj in ex.__dict__.items() if name.startswith("alistirma_")}

    while True:
        print("\n===== NUMPY PRACTICE HUB =====")
        for i, name in enumerate(functions.keys()):
            print(f"{i+1} - {name}")
        print("0 - çıkış")

        choice = input("\nSeçim: ")

        if choice == "0":
            break

        try:
            name = list(functions.keys())[int(choice)-1]
            print(f"\n--- {name} ---")
            result = functions[name]()
            if result is not None:
                print(result)
        except:
            print("Hatalı seçim!")

if __name__ == "__main__":
    menu()