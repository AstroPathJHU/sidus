{% if obj.display and is_own_page and not obj.is_top_level_object %}
{# Use the object id for reference in case of conflicts #}
:py:mod:`~.{{ obj.id }}`
{{ "=" * obj.id|length }}{{ "=" * 100 }}

.. py:module:: {{ obj.name }}

      {% if obj.docstring %}
.. autoapi-nested-parse::

   {{ obj.docstring|indent(3) }}
      {% endif %}
      {% set visible_children = obj.children %}
      {% block contents %}
      {% set visible_types = ["class", "function", "exception"] %}
      {% set visible_typed_children = 
         visible_children
         | selectattr("type", "in", visible_types) 
         | list %}
      {% set own_page_typed_children = visible_typed_children | selectattr("imported", "equalto", False) | list %}
      {% set inherited_typed_children = visible_typed_children | selectattr("imported", "equalto", True) | list %}
      {% if own_page_typed_children %}
.. toctree::
   :hidden:

         {% for type in visible_types %}
            {% set own_page_children = own_page_typed_children | selectattr("type", "equalto", type) | list %}
            {% if own_page_children %}
               {% for item in own_page_children %}
   {{ item.include_path }}
               {% endfor %}
            {% endif %}
         {% endfor %}
      {% endif %}

      {% for type in visible_types %}
         {% set own_page_children = own_page_typed_children | selectattr("type", "equalto", type) | list %}
         {% set inherited_children = inherited_typed_children | selectattr("type", "equalto", type) | list %}
         {% if own_page_children or inherited_children %}

:mod:`~.{{ obj.id }}` *{{ type | capitalize }}{% if type == 'class' %}e{% endif %}s*
{{ "-" * obj.id | length }}{{ "-" * 100 }}

.. autoapisummary::
   :signatures: none

            {% if own_page_children %}
               {% for item in own_page_children %}
   {{ item.id }}
               {% endfor %}
            {% endif %}
            {% if inherited_children %}
               {% for item in inherited_children %}
                  {% if obj.id in item.obj["original_path"] %}
   {{ item.obj["original_path"] }}
                  {% endif %}
               {% endfor %}
            {% endif %}
         
         {% endif %}
      {% endfor %}
      {% endblock %}
      {% block subpackages %}
      {% set visible_subpackages = obj.subpackages | selectattr("display") | list %}
      {% set visible_submodules = obj.submodules | selectattr("display") | list %}
      {% set visible_submodules = (visible_subpackages + visible_submodules)|sort %}
      {% if visible_submodules %}

:mod:`~.{{ obj.id }}` *Module Reference*
{{ "-" * obj.id | length }}{{ "-" * 100 }}

.. toctree::
   :hidden:

         {% for submodule in visible_submodules %}
   {{ submodule.include_path }}
         {% endfor %}

.. autoapisummary::
   :signatures: none

         {% for submodule in visible_submodules %}
   {{ submodule.id }}
         {% endfor %}
      {% endif %}
      {% endblock %}
      {% block data %}
      {% set possible_types = obj.children
         | selectattr("type", "equalto", "data")
         | selectattr("is_special_member", "equalto", False)
         | selectattr("imported", "equalto", False)
         | list %}
      {% if possible_types %}

:mod:`~.{{ obj.id }}` *Contents*
{{ "-" * obj.id | length }}{{ "-" * 100 }}
         {% set own_page_possible_type = possible_types
            | selectattr("type", "in", own_page_types)
            | list %}
         {% if own_page_possible_type %}

.. toctree::
   :hidden:

            {% for obj_item in own_page_possible_type %}
   {{ obj_item.include_path }}
            {% endfor %}
         {% endif %}

.. autoapisummary::
   :signatures: none
   
         {% for obj_item in possible_types %}
   {{ obj_item.id }}
         {% endfor %}
         {% for obj_item in possible_types %}
            {% if obj_item.type not in own_page_types %}

{{ obj_item.render()|indent(3) }}
            {% endif %}
         {% endfor %}
      {% endif %}
      {% endblock %}
{% endif %}