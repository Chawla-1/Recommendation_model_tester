from flask import Flask, render_template, request
from model import InternshipRecommenderDL

app = Flask(__name__)
recommender = InternshipRecommenderDL("internships_india.csv")

@app.route("/", methods=["GET","POST"])
def index():
    recommendations = []
    if request.method=="POST":
        skills = request.form.get("skills","")
        sector = request.form.get("sector","")
        location = request.form.get("location","")
        candidate_profile = {
            "Skills Required": skills,
            "Sector": sector,
            "Location": location
        }
        recommendations = recommender.recommend(candidate_profile, top_n=5)
    return render_template("index.html", recommendations=recommendations)

if __name__=="__main__":
    app.run(debug=True)