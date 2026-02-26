import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque

class ConnectXCNN(nn.Module):
    def __init__(self):
        super(ConnectXCNN, self).__init__()
        # Couche 1 : Détecte les motifs de base (3x3)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        # Couche 2 : Approfondit la détection des alignements
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        # Couche 3 : Prépare la décision finale
        self.conv3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        
        # Couches de décision (Denses)
        self.fc1 = nn.Linear(64 * 6 * 7, 256)
        self.fc2 = nn.Linear(256, 7) # Une sortie par colonne possible

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(-1, 64 * 6 * 7) # Aplatissement
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    
class DQNAgentCNN:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ConnectXCNN().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0005)
        self.memory = deque(maxlen=20000) # Stocke 20 000 coups passés
        self.gamma = 0.99
        self.epsilon = 1.0 # On repart à 100% d'exploration
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9997

    def preprocess(self, board, mark):
        # Transforme la liste plate en matrice normalisée (-1, 0, 1)
        matrix = np.array(board).reshape(6, 7)
        obs = np.zeros((6, 7))
        obs[matrix == mark] = 1
        obs[(matrix != mark) & (matrix != 0)] = -1
        return torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0).to(self.device)

    def choose_action(self, board, mark, available_moves):
        if random.random() < self.epsilon:
            return random.choice(available_moves)
        
        with torch.no_grad():
            self.model.eval() # Toujours mettre en eval pour l'inférence
            state_t = self.preprocess(board, mark)
            q_values = self.model(state_t).squeeze(0) # On enlève la dimension de batch pour avoir (7,)
            
            # On applique un masque radical
            masked_q = torch.full((7,), -1e10).to(self.device)
            for m in available_moves:
                masked_q[m] = q_values[m]
            
            return int(torch.argmax(masked_q).item())

    def learn(self, batch_size=64):
        if len(self.memory) < batch_size: return
        
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Conversion en tenseurs pour calcul parallèle
        states = torch.cat(states)
        next_states = torch.cat(next_states)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Calcul des valeurs Q
        current_q = self.model(states).gather(1, actions.unsqueeze(1))
        next_q = self.model(next_states).max(1)[0].detach()
        target_q = rewards + (1 - dones) * self.gamma * next_q

        loss = F.mse_loss(current_q.squeeze(), target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay