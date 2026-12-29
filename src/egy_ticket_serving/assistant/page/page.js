// Every text goes in with textContent, so a ticket can never add HTML to the page.

const TEAMS = {
  BILLING: ["الحسابات", "Billing"],
  DELIVERY: ["التوصيل", "Delivery"],
  RETURNS: ["المرتجعات", "Returns"],
  PRODUCT: ["المنتجات", "Product"],
  OTHER: ["أخرى", "Other"],
};
const URGENCIES = { LOW: ["منخفض", "Low"], NORMAL: ["عادي", "Normal"], HIGH: ["عالي", "High"] };
const PAYMENTS = { card: ["كارت", "Card"], cash_on_delivery: ["كاش عند الاستلام", "Cash on delivery"] };
const STATES = {
  preparing: ["بيتجهز", "Preparing"],
  on_the_way: ["في الطريق", "On the way"],
  delivered: ["وصل", "Delivered"],
  returned: ["المنتج رجع للمتجر", "Item returned"],
  refunded: ["المبلغ اترد", "Refunded"],
};
const NOT_DELIVERED = ["لسه ما وصلش", "Not yet"];
const NO_AGREED_DATE = ["مفيش", "None"];

const SERVER_DOWN = "البرنامج مش شغال على الكمبيوتر ده. محتاج يتشغل من جديد، وبعدها تتفتح الصفحة تاني.";
const TICKET_REFUSED = "الرسالة فاضية أو فيها رموز مش مقروءة. محتاجة تتنسخ من جديد.";

// Arabic words with Western digits, as in the replies.
const money = new Intl.NumberFormat("ar-EG-u-nu-latn");
const calendar = new Intl.DateTimeFormat("ar-EG-u-nu-latn", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

const byId = (id) => document.getElementById(id);
const pounds = (amount) => `${money.format(amount)} جنيه`;
const inWords = (isoDate) => calendar.format(new Date(isoDate));
const limitInWords = ({ name, last_day: lastDay, passed }) =>
  passed ? `مدة ${name} خلصت. آخر يوم كان ${inWords(lastDay)}.` : `مدة ${name} لحد ${inWords(lastDay)}.`;

const form = byId("ticket-form");
const ticket = byId("ticket");
const orderNumber = byId("order-number");
const button = form.querySelector("button");

let orders = new Map();
let latestQuestion = 0;

function english(text) {
  const small = document.createElement("small");
  small.lang = "en";
  small.dir = "ltr";
  small.textContent = text;
  return small;
}

function setBilingual(id, [arabic, translation]) {
  byId(id).replaceChildren(arabic, " ", english(translation));
}

function fillList(id, children) {
  byId(id).replaceChildren(...children.map((content) => {
    const item = document.createElement("li");
    item.append(...content);
    return item;
  }));
}

function setDate(id, isoDate, whenMissing) {
  if (isoDate) byId(id).textContent = inWords(isoDate);
  else setBilingual(id, whenMissing);
}

function orderOption(order) {
  const option = document.createElement("option");
  option.value = order.number;
  // An option cannot hold <bdi>, so invisible isolation marks keep a Latin item name in place.
  const items = order.items.map((item) => `\u2068${item.name}\u2069`).join(" و");
  option.textContent = `${order.number}: ${items}`;
  return option;
}

function showOrder(order) {
  byId("order").hidden = false;
  byId("order-heading").textContent = order.number;
  fillList("order-items", order.items.map((item) => {
    const name = document.createElement("bdi");
    name.append(item.name, " ", english(item.english));
    return [name, pounds(item.price_egp)];
  }));
  byId("order-total").textContent = pounds(order.total_egp);
  setBilingual("order-payment", PAYMENTS[order.payment]);
  setBilingual("order-state", STATES[order.state]);
  setDate("order-ordered", order.ordered_on);
  setDate("order-agreed", order.agreed_on, NO_AGREED_DATE);
  setDate("order-delivered", order.delivered_on, NOT_DELIVERED);
  byId("order-return").hidden = !order.returned_on;
  if (order.returned_on) setDate("order-returned", order.returned_on);
  byId("order-refund").hidden = !order.refunded_on;
  if (order.refunded_on) setDate("order-refunded", order.refunded_on);
}

function showTimeLimit({ days, days_used: used, last_day: lastDay }) {
  byId("time-used").textContent = `فات ${used} من ${days} يوم. آخر يوم هو ${inWords(lastDay)}.`;
  byId("days").replaceChildren(...Array.from({ length: days + 1 }, (_, day) => {
    const cell = document.createElement("li");
    cell.textContent = day;
    if (day < used) cell.className = "used";
    if (day === used) cell.className = "today";
    return cell;
  }));
}

function showPolicy(policy) {
  byId("policy").hidden = !policy;
  byId("no-policy").hidden = Boolean(policy);
  if (!policy) return;
  byId("policy-id").textContent = policy.id;
  byId("policy-text").textContent = policy.text;
  byId("policy-english").textContent = policy.english;
  byId("policy-source").textContent = `Source: ${policy.source.reference}`;
  showTimeLimit(policy.time_limits[0]);
}

function paragraph(text, className) {
  const line = document.createElement("p");
  line.className = className;
  line.textContent = text;
  return line;
}

function possiblePolicy(policy) {
  const id = document.createElement("strong");
  id.dir = "ltr";
  id.textContent = policy.id;
  const translation = paragraph(policy.english, "english");
  translation.lang = "en";
  translation.dir = "ltr";
  const limits = policy.time_limits.map((limit) => paragraph(limitInWords(limit), "limit"));
  return [id, paragraph(policy.text, ""), ...limits, translation];
}

function showPossiblePolicies(policies) {
  byId("possible").hidden = false;
  fillList("possible-policies", policies.map(possiblePolicy));
  const passed = policies.flatMap((policy) => policy.time_limits).filter((limit) => limit.passed);
  byId("passed").hidden = passed.length === 0;
  // Two policies can share a time limit, and it is stated once.
  const byName = new Map(passed.map((limit) => [limit.name, limit]));
  fillList("passed-limits", [...byName.values()].map((limit) => [limitInWords(limit), " ", english(limit.english)]));
}

function showAnswer(answer) {
  byId("empty").hidden = true;
  byId("draft").hidden = false;
  setBilingual("team", TEAMS[answer.team]);
  setBilingual("urgency", URGENCIES[answer.urgency]);
  byId("urgency").classList.toggle("high", answer.urgency === "HIGH");
  byId("summary").textContent = answer.summary;
  byId("reply").textContent = answer.reply;
  byId("missing").hidden = answer.missing_information.length === 0;
  fillList("missing-items", answer.missing_information.map((item) => [item]));
  showPolicy(answer.cited_policies[0]);
  showPossiblePolicies(answer.possible_policies);
}

// A draft belongs to one ticket and one order, so changing either removes it.
function clearAnswer() {
  latestQuestion += 1;
  byId("empty").hidden = false;
  for (const id of ["draft", "passed", "policy", "no-policy", "possible"]) byId(id).hidden = true;
  byId("error").textContent = "";
}

function showLength() {
  byId("ticket-length").textContent = `${ticket.value.length} من ${ticket.maxLength} حرف`;
}

async function askForDraft(event) {
  event.preventDefault();
  clearAnswer();
  const question = latestQuestion;
  button.disabled = true;
  try {
    const response = await fetch("/api/assist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: ticket.value, order_number: orderNumber.value }),
    });
    const answer = await response.json();
    if (question !== latestQuestion) return;
    if (response.ok) showAnswer(answer);
    else byId("error").textContent = TICKET_REFUSED;
  } catch {
    if (question === latestQuestion) byId("error").textContent = SERVER_DOWN;
  } finally {
    button.disabled = false;
  }
}

async function start() {
  let store;
  try {
    store = await (await fetch("/api/store")).json();
  } catch {
    byId("error").textContent = SERVER_DOWN;
    return;
  }
  orders = new Map(store.orders.map((order) => [order.number, order]));
  orderNumber.replaceChildren(...store.orders.map(orderOption));
  ticket.maxLength = store.max_ticket_characters;
  showLength();
  showOrder(store.orders[0]);
}

form.addEventListener("submit", askForDraft);
ticket.addEventListener("input", () => { clearAnswer(); showLength(); });
orderNumber.addEventListener("change", () => { clearAnswer(); showOrder(orders.get(orderNumber.value)); });
start();
