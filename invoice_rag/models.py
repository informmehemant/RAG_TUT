from pydantic import BaseModel, Field
from typing import List,Optional

class LineItem(BaseModel):
    description: Optional[str] = Field( None, description="what the Item/service is") # this means not required
    quantity: float = Field( description="How many units")
    unit_price: float = Field( description="price per unit")
    total: float = Field( description="Total Price =quantity * unit_price")

class InvoiceData(BaseModel):
    invoice_number: Optional[str] = Field(None, description="Unique Invoice Id")
    invoice_date: Optional[str] = Field(None, description="Date issued")
    due_date: Optional[str] = Field(None, description="Payment deadline")
    vendor_name: Optional[str] = Field(None, description="who sent the invoice")
    vendor_address: Optional[str] = Field(None, description="Vendor Address")
    customer_name: Optional[str] = Field(None, description="Who it's billed to")
    customer_address: Optional[str] = Field(None, description="Customer Address")
    invoice_address: Optional[str] = Field(None, description="Invoice Address")
    line_items: List[LineItem] = Field(default_factory=list, description="All items/services")
    subtotal: float = Field( description="sum before tax") # this means required
    tax: Optional[float] = Field(None, description="Tax amount")
    total_amount: float = Field( description="Final amount due")
    payment_terms: Optional[str] = Field(None, description="Terms")