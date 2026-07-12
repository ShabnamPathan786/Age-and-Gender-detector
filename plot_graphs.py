import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_history():
    with open('history.json', 'r') as f:
        history = json.load(f)
        
    plt.figure(figsize=(14, 6))
    
    # Plot Training vs Validation Error (Loss)
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], label='Training Error (Loss)', color='red', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Error (Loss)', color='salmon', linewidth=2, linestyle='--')
    plt.title('Training vs Validation Error (Total Loss)', fontsize=14, pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Error (Loss)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=11)
    
    # Plot Training vs Validation Accuracy (Gender)
    plt.subplot(1, 2, 2)
    plt.plot(history['gender_output_accuracy'], label='Training Accuracy', color='blue', linewidth=2)
    plt.plot(history['val_gender_output_accuracy'], label='Validation Accuracy', color='lightblue', linewidth=2, linestyle='--')
    plt.title('Training vs Validation Accuracy (Gender)', fontsize=14, pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=11)
    
    plt.tight_layout(pad=3.0)
    plt.savefig('training_graphs.png', dpi=300, bbox_inches='tight')
    print("Graph successfully updated and saved as 'training_graphs.png'")

if __name__ == '__main__':
    plot_history()
