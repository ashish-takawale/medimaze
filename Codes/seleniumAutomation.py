import json
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

driver = webdriver.Chrome()

# Open login page
driver.get("https://ihip.mohfw.gov.in/idsp/#!/login")  # replace with actual login URL
driver.maximize_window()
time.sleep(2)

# Enter username and password
driver.find_element(By.XPATH, '//*[@id="exampleInputEmail1"]').send_keys("lb27pun0069")
driver.find_element(By.XPATH, '//*[@id="exampleInputPassword1"]').send_keys("pun@649")

# Wait for user to enter captcha and submit manually
print("Waiting 7 seconds for manual captcha input and login...")
time.sleep(10)

# Click the post-login button
try:
    post_login_btn = driver.find_element(By.XPATH, "/html/body/div[4]/div/div/div[3]/button[1]")
    post_login_btn.click()
    print("Post-login button clicked.")
except:
    print("Post-login button not found or already clicked.")

# Click the dropdown button
time.sleep(2)
driver.find_element(By.XPATH, '//*[@id="bs-example-navbar-collapse-1"]/ul[2]/li[1]/a').click()

# Click the 8th item in the dropdown
time.sleep(1)
driver.find_element(By.XPATH, '//*[@id="bs-example-navbar-collapse-1"]/ul[2]/li[1]/ul/li[8]/a').click()

# Wait for page to load, then click the new form button
time.sleep(3)
driver.find_element(By.XPATH, '//*[@id="lformnewid"]/h4/a/span').click()

# Load patient data
with open("details.json") as f:
    data = json.load(f)

patients = data["personalInfo"]

# Fill for first patient
p = patients[0]

# Debug: Print page source snippet
with open("page_source.html", "w", encoding="utf-8") as f:
    f.write(driver.page_source)
print("Saved page source for inspection.")

# Wait for form fields to become visible
wait = WebDriverWait(driver, 10)
# Fill in contact number
mob_xpath = '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[1]/div[2]/input'
wait.until(EC.visibility_of_element_located((By.XPATH, mob_xpath))).send_keys(p["ContactNumber"])

# # Step 2: Click on firstname field (to trigger popup check)
# wait.until(EC.element_to_be_clickable((By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[1]/input'))).click()
# time.sleep(2)

# Check for popup (wait 10s if popup appears, else continue)
# try:
#     # If popup appears, wait and click reset
#     print("Checking for existing patient popup...")
#     time.sleep(10)  # Let user select patient manually
#     driver.find_element(By.XPATH, '//*[@id="lformnew"]/div/form/div[4]/span[1]/button').click()
#     print("Existing patient handled via reset.")
# except:
#     # No popup, fill new patient details
#     print("New patient - filling details.")
#     driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[1]/input').send_keys(p["firstName"])
#     if "middleName" in p:
#         driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[2]/input').send_keys(p["middleName"])
#     if "lastName" in p:
#         driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[3]/input').send_keys(p["lastName"])
#     time.sleep(2)

print("New patient - filling details.")
# Fill in Name
driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[1]/input').send_keys(p["firstName"])
if "middleName" in p:
    driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[2]/input').send_keys(p["middleName"])
if "lastName" in p:
    driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[3]/input').send_keys(p["lastName"])
time.sleep(3)


# Step 3: Age
driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[2]/div[4]/label[2]/input').click()
driver.find_element(By.XPATH, '//*[@id="lformnew"]/div/form/div[1]/div/fieldset[1]/div[2]/div[6]/table/tbody/tr/td[1]/input').send_keys(p["age"]["years"])
driver.find_element(By.XPATH, '//*[@id="lformnew"]/div/form/div[1]/div/fieldset[1]/div[2]/div[6]/table/tbody/tr/td[3]/input').send_keys(p["age"]["months"])
driver.find_element(By.XPATH, '//*[@id="lformnew"]/div/form/div[1]/div/fieldset[1]/div[2]/div[6]/table/tbody/tr/td[4]/input').send_keys(p["age"]["days"])

time.sleep(3)

# Step 4: Gender
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[3]/div[1]/select')).select_by_visible_text(p["gender"])

time.sleep(3)

# If female, handle pregnant field
if p["gender"].lower() == "female":
    Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[3]/div[2]/select')).select_by_visible_text(p["pregnant"])

time.sleep(3)

# Step 5: ID Type
id_type = p["idType"]["type"]
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[3]/div[3]/select')).select_by_visible_text(id_type)

time.sleep(3)

if id_type.lower() == "others":
    driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[3]/div[4]/input').send_keys(p["idType"]["otherType"])
    driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[3]/div[5]/input').send_keys(p["idType"]["value"])
elif id_type.lower() not in ["not available"]:
    driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[3]/div[5]/input').send_keys(p["idType"]["value"])
time.sleep(3)

# Step 6: Location fields
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[4]/div[3]/select')).select_by_visible_text(p["Location"]["Taluka"])
time.sleep(5)
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[1]/div[4]/div[4]/select')).select_by_visible_text(p["Location"]["Village"])
time.sleep(2)

# Step 7: Provisional Diagnosis
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[2]/div/div[1]/select')).select_by_visible_text(p["PD"])
time.sleep(4)

# # Step 8: Onset Date
# driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[2]/div/div[2]/div[1]/input').send_keys(p["OnsetDate"])
onset_date = p["OnsetDate"]  # e.g., "2025-03-18"
onset_xpath = '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[2]/div/div[2]/div[1]/input'
onset_input = driver.find_element(By.XPATH, onset_xpath)
driver.execute_script("arguments[0].value = arguments[1];", onset_input, onset_date)
time.sleep(4)

# Step 9: OPD/IPD
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[2]/div/div[3]/select')).select_by_visible_text(p["Department"])
time.sleep(3)

#If IPD, then set Admission date
if p["Department"].lower() == "ipd":
    admission_date = p["AdmissionDate"]  # e.g., "2025-03-18"
    admission_xpath = '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[2]/div/div[4]/div/input'
    admission_input = driver.find_element(By.XPATH, admission_xpath)
    driver.execute_script("arguments[0].value = arguments[1];", admission_input, admission_date)
time.sleep(3)

#if Provisional Diagnosis is others then set Test suspected for
if p["PD"].lower() == "others":
    Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[3]/div/div[1]/div[1]/select')).select_by_visible_text(p["TestSuspectedFor"])
time.sleep(3)

# Type of Sample
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[3]/div/div[1]/div[3]/select')).select_by_visible_text(p["TypeofSample"])
time.sleep(3)

#If Type of sample is others then fill in sample
if p["TypeofSample"].lower() == "others":
    driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[3]/div/div[1]/div[4]/input').send_keys(p["entersample"])
time.sleep(3)

# Collection Date
collection_date = p["CollectionDate"]  # e.g., "2025-03-18"
collection_xpath = '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[3]/div/div[1]/div[5]/div[1]/input'
collection_input = driver.find_element(By.XPATH, collection_xpath)
driver.execute_script("arguments[0].value = arguments[1];", collection_input, collection_date)
time.sleep(3)

# Test Performed
Select(driver.find_element(By.XPATH, '/html/body/div[1]/main/div/div[2]/div[3]/div/div/div/div[2]/div/form/div[1]/div/fieldset[3]/div/div[1]/div[6]/select')).select_by_visible_text(p["TestPerformed"])

# Final wait for review
print("Form filled. Review in browser.")
time.sleep(10)

# Close browser
driver.quit()   
