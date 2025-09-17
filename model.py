import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
from rapidfuzz import fuzz

class InternshipRecommenderDL:
    def __init__(self, csv_path="internships_india.csv"):
        self.df = pd.read_csv(csv_path)
        self.df['CombinedText'] = (
            self.df['Job Title'].fillna('') + " " +
            self.df['Company'].fillna('') + " " +
            self.df['Sector'].fillna('') + " " +
            self.df['Skills Required'].fillna('') + " " +
            self.df['Location'].fillna('')
        )
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings_list = self.model.encode(self.df['CombinedText'].tolist(), convert_to_tensor=True)
        self.embeddings_tensor = torch.stack([e for e in embeddings_list])

    def recommend(self, candidate_profile, top_n=5):
        candidate_text = " ".join(candidate_profile.values())
        candidate_embedding = self.model.encode(candidate_text, convert_to_tensor=True)
        scores = util.cos_sim(candidate_embedding, self.embeddings_tensor)[0]

        # --- Location priority (exact + fuzzy) ---
        if candidate_profile.get("Location", "").strip():
            location = candidate_profile["Location"].strip().lower()
            for i, loc in enumerate(self.df['Location'].fillna('').str.lower()):
                if not loc:
                    continue
                if location == loc:
                    scores[i] += 0.4  # strong boost for exact match
                elif fuzz.partial_ratio(location, loc) >= 80:
                    scores[i] += 0.2  # smaller boost for nearby match

        top_indices = torch.topk(scores, k=top_n).indices
        recommendations = self.df.iloc[top_indices][['Job Title','Company','Location','Sector','Skills Required']]
        return recommendations.to_dict(orient='records')