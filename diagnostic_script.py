
from helpers import get_imbalanced_data

def main():
    print("Running diagnostic...")
    result = get_imbalanced_data()
    
    print(f"Result type: {type(result)}")
    print(f"Number of items: {len(result)}")
    
    for i, item in enumerate(result):
        print(f"Item {i} type: {type(item)}")
        if hasattr(item, 'shape'):
            print(f"Item {i} shape: {item.shape}")
        elif isinstance(item, tuple):
            print(f"Item {i} contents: {[type(x) for x in item]}")
            if len(item) > 0 and hasattr(item[0], 'shape'):
                print(f"First element shape: {item[0].shape}")

if __name__ == '__main__':
    main()
