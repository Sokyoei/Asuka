# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -all,jupytext
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %%
import cv2
import matplotlib.pyplot as plt
import requests

from asuka.config import settings

# %% [markdown]
# # Ultralytics VLM

# %% [markdown]
# ## API

# %%
url = "https://api.ultralytics.com/v1/predict"
headers = {"Authorization": f"Bearer {settings.ULTRALYTICS_API_KEY}"}
data = {"model": "vlm-4b", "classes": ["forklift", "person"]}
image_path = settings.IMAGES_DIR / "bus.jpg"

with open(image_path, "rb") as f:
    response = requests.post(url, headers=headers, data=data, files={"file": f}, timeout=130)

response.raise_for_status()
prediction = response.json()["images"][0]
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)

for result in prediction["results"]:
    box = result["box"]
    x1, y1, x2, y2 = (int(box[key]) for key in ("x1", "y1", "x2", "y2"))
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(
        image, result["name"], (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA
    )

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
